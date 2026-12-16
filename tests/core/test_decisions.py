import asyncio
import json

import httpx
import pytest

from berangaria.core import decisions
from berangaria.core.decisions import (
    ChoiceAnswer,
    DecisionBlockedError,
    DecisionError,
    DecisionTransientError,
    NoulAnswer,
    ScoreAnswer,
    choice_question,
    evaluate_decisions,
    noul_question,
)


def test_choice_question_validates_option_bounds():
    with pytest.raises(ValueError):
        choice_question("Pick one", {"only_one": "desc"})


def test_evaluate_decisions_sends_expected_wire_payload_and_parses_answers(monkeypatch):
    captured = {}

    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {
                "answers": {
                    "q_bin": {"type": "noul", "noul": 0.91, "confidence": 0.91},
                    "q_pick": {
                        "type": "choice",
                        "choice": "opt_b",
                        "probabilities": {"opt_a": 0.12, "opt_b": 0.88},
                        "confidence": 0.88,
                    },
                    "q_score": {
                        "type": "score",
                        "score": 1.75,
                        "probabilities": {"0": 0.05, "1": 0.15, "2": 0.80},
                        "confidence": 0.80,
                    },
                },
                "usage": {"total_input_tokens": 42},
            }

    class Client:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json, headers):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return Response()

    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(decisions, "GEMINI_DECISION_MODEL", "gemini-decision-1")
    monkeypatch.setattr(decisions.httpx, "AsyncClient", Client)

    resp = asyncio.run(
        evaluate_decisions(
            input_text="Привет, я пишу на Python",
            questions={
                "q_bin": noul_question(
                    "Is programming?",
                    true_description="Mentions coding",
                    false_description="Otherwise",
                ),
                "q_pick": choice_question(
                    "Which language?",
                    {"opt_a": "Rust", "opt_b": "Python"},
                ),
            },
            timeout=2.5,
            label="unit_test",
        )
    )

    assert captured["url"] == decisions.GEMINI_DECISIONS_URL
    assert captured["headers"]["x-goog-api-key"] == "secret-key"
    assert captured["timeout"] == 2.5
    assert captured["json"]["model"] == "models/gemini-decision-1"
    assert captured["json"]["questions"]["q_bin"]["type"] == "noul"
    assert captured["json"]["questions"]["q_pick"]["type"] == "choice"
    assert isinstance(resp.answers["q_bin"], NoulAnswer)
    assert resp.answers["q_bin"].probability == pytest.approx(0.91)
    assert isinstance(resp.answers["q_pick"], ChoiceAnswer)
    assert resp.answers["q_pick"].choice == "opt_b"
    assert isinstance(resp.answers["q_score"], ScoreAnswer)
    assert resp.answers["q_score"].score == pytest.approx(1.75)
    assert resp.usage.input_tokens == 42


def test_evaluate_decisions_raises_transient_when_api_key_missing(monkeypatch):
    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "")
    with pytest.raises(DecisionTransientError, match="GEMINI_API_KEY"):
        asyncio.run(
            evaluate_decisions(
                input_text="test",
                questions={"q": noul_question("test?")},
            )
        )


def test_evaluate_decisions_raises_blocked_on_prompt_feedback(monkeypatch):
    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {"prompt_feedback": {"block_reason": "safety"}}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json, headers):
            return Response()

    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(decisions.httpx, "AsyncClient", Client)

    with pytest.raises(DecisionBlockedError, match="safety"):
        asyncio.run(
            evaluate_decisions(
                input_text="blocked",
                questions={"q": noul_question("ok?")},
            )
        )


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (429, DecisionTransientError),
        (503, DecisionTransientError),
        (400, DecisionError),
    ],
)
def test_evaluate_decisions_maps_http_status_codes(monkeypatch, status_code, expected_exc):
    class Response:
        def __init__(self):
            self.status_code = status_code
            self.text = json.dumps({"error": "boom"})

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json, headers):
            return Response()

    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(decisions.httpx, "AsyncClient", Client)

    with pytest.raises(expected_exc):
        asyncio.run(
            evaluate_decisions(
                input_text="hello",
                questions={"q": noul_question("ok?")},
            )
        )


def test_evaluate_decisions_raises_transient_on_timeout(monkeypatch):
    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json, headers):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(decisions.httpx, "AsyncClient", Client)

    with pytest.raises(DecisionTransientError, match="timeout"):
        asyncio.run(
            evaluate_decisions(
                input_text="hello",
                questions={"q": noul_question("ok?")},
            )
        )


def test_decision_debug_audit_logs_emit_structured_telemetry(
    monkeypatch, isolated_db, caplog
):
    import logging

    from berangaria.chat import ambient_decision, memory_context
    from berangaria.core import state
    from berangaria.core.decisions import DecisionResponse, DecisionUsage
    from berangaria.memory import pipeline as memory_pipeline

    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {
                "answers": {"q": {"type": "noul", "noul": 0.82, "confidence": 0.82}},
                "usage": {"total_input_tokens": 17},
            }

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json, headers):
            return Response()

    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(decisions.httpx, "AsyncClient", Client)
    monkeypatch.setattr(memory_context, "FULL_DEBUG_LOGS", True)
    monkeypatch.setattr(memory_pipeline, "FULL_DEBUG_LOGS", True)
    monkeypatch.setattr(ambient_decision, "FULL_DEBUG_LOGS", True)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(
            evaluate_decisions(
                input_text="hi",
                questions={"q": noul_question("ok?")},
                label="audit_probe",
            )
        )

        async def fake_intake(**kwargs):
            return DecisionResponse(
                answers={"has_personal_fact": NoulAnswer(0.91, 0.91)},
                usage=DecisionUsage(20),
            )

        monkeypatch.setattr(memory_pipeline, "evaluate_decisions", fake_intake)
        source = state.MemorySourceRecord(
            id=7,
            scope="private_42",
            author_id="42",
            author_name="Миша",
            message_id=101,
            created_at=1_730_000_000.0,
            text="Я работаю на Rust",
            status="processing",
            attempts=1,
            last_error=None,
        )
        asyncio.run(memory_pipeline.GeminiDecisionIntakeGate().should_extract(source))

        async def fake_verify(**kwargs):
            return DecisionResponse(
                answers={
                    "is_self_assertion": NoulAnswer(0.95, 0.95),
                    "is_durable": NoulAnswer(0.90, 0.90),
                    "is_sincere_and_clear": NoulAnswer(0.88, 0.88),
                    "is_supported": NoulAnswer(0.94, 0.94),
                    "is_safe_privacy": NoulAnswer(0.99, 0.99),
                },
                usage=DecisionUsage(30),
            )

        monkeypatch.setattr(memory_pipeline, "evaluate_decisions", fake_verify)
        asyncio.run(
            memory_pipeline.GeminiDecisionMemoryVerifier().verify(
                source,
                memory_pipeline.MemoryCandidate(
                    "Миша работает на Rust", "работаю на Rust", "skills.lang"
                ),
            )
        )

        async def fake_retrieval(**kwargs):
            return DecisionResponse(
                answers={
                    "f_0": NoulAnswer(0.89, 0.89),
                    "f_1": NoulAnswer(0.15, 0.85),
                },
                usage=DecisionUsage(40),
            )

        monkeypatch.setattr(memory_context, "evaluate_decisions", fake_retrieval)
        asyncio.run(
            memory_context.rerank_facts_with_decisions(
                dialogue_snippet="Миша: чиню код на расте",
                user_name="Миша",
                facts=["Миша работает на Rust", "Миша любит пиво"],
                threshold=0.60,
                max_chars=1200,
                search_limit=8,
                timeout=2.0,
            )
        )

        async def fake_ambient(**kwargs):
            return DecisionResponse(
                answers={
                    "should_stay_out": NoulAnswer(0.10, 0.90),
                    "good_hook": NoulAnswer(0.85, 0.85),
                    "implicit_followup": NoulAnswer(0.05, 0.95),
                },
                usage=DecisionUsage(50),
            )

        monkeypatch.setattr(ambient_decision, "evaluate_decisions", fake_ambient)
        monkeypatch.setattr(state, "random_reply_chance", 10)
        token = state.record_group_activity(-500)
        asyncio.run(
            ambient_decision.decide_ambient_reply(
                chat_id=-500,
                activity_token=token,
                previous_history=[],
                history_with_current=[
                    {
                        "role": "user",
                        "author_name": "Миша",
                        "content": "[Message: пицца с ананасами топ]",
                    }
                ],
                current_created_at=1_730_000_000.0,
                mode="modulate",
            )
        )

    joined = "\n".join(record.getMessage() for record in caplog.records)
    assert "Decisions[audit_probe]:" in joined
    assert "latency=" in joined
    assert "MemoryIntake[decisions]:" in joined
    assert "MemoryVerify[decisions]:" in joined
    assert "self=0.95 durable=0.90 sincere=0.88 supported=0.94 privacy=0.99" in joined
    assert "MemoryRetrieval[decisions]:" in joined
    assert "[KEEP 0.89]" in joined
    assert "[SKIP 0.15]" in joined
    assert "Ambient[modulate]:" in joined
    assert "msg=" in joined


@pytest.mark.parametrize(
    "bad_value",
    ["invalid", "NaN", float("nan"), True, False, float("inf"), float("-inf"), "inf", []],
)
def test_parse_answer_rejects_malformed_noul_probabilities(bad_value):
    """M29: malformed noul probability must raise DecisionTransientError, not coerce to 0.0."""
    with pytest.raises(DecisionTransientError):
        decisions._parse_answer("q_bin", {"type": "noul", "noul": bad_value})


@pytest.mark.parametrize(
    "bad_value",
    ["invalid", "NaN", True, float("inf"), float("-inf")],
)
def test_parse_answer_rejects_malformed_choice_and_score_values(bad_value):
    """M29: malformed choice/score probabilities, scores, and confidences raise transient error."""
    with pytest.raises(DecisionTransientError):
        decisions._parse_answer(
            "q_choice",
            {"type": "choice", "choice": "opt_a", "probabilities": {"opt_a": bad_value}},
        )
    with pytest.raises(DecisionTransientError):
        decisions._parse_answer(
            "q_choice",
            {"type": "choice", "choice": "opt_a", "confidence": bad_value},
        )
    with pytest.raises(DecisionTransientError):
        decisions._parse_answer("q_score", {"type": "score", "score": bad_value})
    with pytest.raises(DecisionTransientError):
        decisions._parse_answer(
            "q_score",
            {"type": "score", "score": 1.0, "probabilities": {"1": bad_value}},
        )


def test_parse_answer_still_clamps_valid_finite_out_of_range_probabilities():
    low = decisions._parse_answer("q_low", {"type": "noul", "noul": -0.001})
    high = decisions._parse_answer("q_high", {"type": "noul", "noul": 1.001})
    assert isinstance(low, NoulAnswer)
    assert isinstance(high, NoulAnswer)
    assert low.probability == 0.0
    assert high.probability == 1.0


def test_evaluate_decisions_reuses_pooled_async_client_with_per_request_timeout(
    monkeypatch,
):
    from berangaria.core import http_pool

    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(decisions, "GEMINI_DECISION_MODEL", "gemini-decision-1")

    seen_timeouts: list[float] = []

    async def _run():
        client = http_pool.get_async_client("gemini")
        client._mounts.clear()
        client._transport = httpx.MockTransport(
            lambda req: (
                seen_timeouts.append(req.extensions["timeout"]["read"]),
                httpx.Response(
                    200,
                    json={
                        "answers": {
                            "q": {"type": "noul", "noul": 0.77, "confidence": 0.77}
                        },
                        "usage": {"total_input_tokens": 9},
                    },
                ),
            )[1]
        )
        try:
            r1 = await evaluate_decisions(
                input_text="one",
                questions={"q": noul_question("ok?")},
                timeout=1.25,
            )
            r2 = await evaluate_decisions(
                input_text="two",
                questions={"q": noul_question("ok?")},
                timeout=3.75,
            )
            assert isinstance(r1.answers["q"], NoulAnswer)
            assert isinstance(r2.answers["q"], NoulAnswer)
            assert http_pool.get_async_client("gemini") is client
            assert client.is_closed is False
            assert seen_timeouts == [pytest.approx(1.25), pytest.approx(3.75)]
        finally:
            await http_pool.close_all_async_clients()

    asyncio.run(_run())
