import asyncio
import time
from types import SimpleNamespace

from berangaria.chat import ambient_decision, handlers, message_queue
from berangaria.chat.ambient_decision import (
    AmbientDecisionOutcome,
    AmbientDecisionScores,
    build_ambient_context,
    compute_modulated_chance,
    decide_ambient_reply,
)
from berangaria.chat.turn_outcome import TurnOutcome
from berangaria.core import state
from berangaria.core.decisions import (
    DecisionResponse,
    DecisionTransientError,
    DecisionUsage,
    NoulAnswer,
)


def test_build_ambient_context_strips_tags_and_detects_assistant_presence():
    history = [
        {"role": "system", "content": "summary"},
        {"role": "user", "author_name": "Аня", "content": "[User: Аня] [Time: 10:00] [Message: привет]"},
        {"role": "assistant", "content": "чё каво"},
        {"role": "user", "author_name": "Миша", "content": "[User: Миша] [Time: 10:01] [Message: да вот чиним память]"},
    ]

    text, recent_assistant = build_ambient_context(history, max_messages=6, max_chars=1600)

    assert recent_assistant is True
    assert "[Аня]: привет" in text
    assert "[Бер]: чё каво" in text
    assert "[Миша]: да вот чиним память" in text
    assert "[Time:" not in text


def test_build_ambient_context_drops_stale_messages_older_than_max_age():
    history = [
        {"role": "user", "author_name": "Аня", "created_at": 1000.0, "content": "[Message: старая шутка]"},
        {"role": "assistant", "created_at": 1020.0, "content": "старый ответ бер"},
        {"role": "user", "author_name": "Миша", "created_at": 1500.0, "content": "[Message: свежая реплика]"},
        {"role": "user", "author_name": "Миша", "created_at": 1600.0, "content": "[Message: у меня 5070 ti]"},
    ]

    text, recent_assistant = build_ambient_context(
        history,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )

    assert recent_assistant is False
    assert "старая шутка" not in text
    assert "старый ответ бер" not in text
    assert "[Миша]: свежая реплика" in text
    assert "[Миша]: у меня 5070 ti" in text


def test_memory_context_snippet_drops_stale_history_but_keeps_explicit_reply():
    key = "group_-999"
    state.histories[key] = [
        {"role": "user", "author_name": "Миша", "created_at": 1000.0, "content": "[Message: старый тест]"},
        {"role": "user", "author_name": "Аня", "created_at": 1500.0, "content": "[Message: какую карту взял?]"},
    ]
    try:
        snippet = message_queue._build_memory_context_snippet(
            key,
            "-999_42",
            "Олег",
            "какой у тебя корпус?",
            user_name="Миша",
            max_messages=4,
            current_created_at=1600.0,
            max_age_seconds=300.0,
        )
    finally:
        state.histories.pop(key, None)

    assert "старый тест" not in snippet
    assert "Аня: какую карту взял?" in snippet
    assert "[Ответ на Олег]: какой у тебя корпус?" in snippet


def test_compute_modulated_chance_handles_stay_out_hook_and_followup():
    stay_out, reason = compute_modulated_chance(
        base_chance=20.0,
        raw_config_base=10,
        presence_active=False,
        recent_assistant_present=False,
        scores=AmbientDecisionScores(stay_out=0.82, good_hook=0.90, implicit_followup=0.10),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert stay_out == 0.0
    assert reason == "stay_out"

    boosted, reason = compute_modulated_chance(
        base_chance=15.0,
        raw_config_base=10,
        presence_active=True,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.75, good_hook=0.40, implicit_followup=0.88),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert boosted >= 85.0
    assert reason == "implicit_followup"

    guaranteed, reason = compute_modulated_chance(
        base_chance=3.18,
        raw_config_base=10,
        presence_active=True,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.04, good_hook=0.79, implicit_followup=0.97),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert guaranteed == 100.0
    assert reason == "implicit_followup"

    # Without active bot presence, implicit_followup must not bypass stay_out or boost.
    no_presence, reason = compute_modulated_chance(
        base_chance=10.0,
        raw_config_base=10,
        presence_active=False,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.10, good_hook=0.85, implicit_followup=0.92),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert reason == "modulated"
    assert no_presence > 15.0


def test_decide_ambient_reply_respects_random_zero(monkeypatch):
    monkeypatch.setattr(state, "random_reply_chance", 0)
    token = state.record_group_activity(-100)

    async def fail_if_called(**kwargs):
        raise AssertionError("Decisions API must not be called when /random 0")

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", fail_if_called)

    outcome = asyncio.run(
        decide_ambient_reply(
            chat_id=-100,
            activity_token=token,
            previous_history=[],
            history_with_current=[{"role": "user", "author_name": "Миша", "content": "привет всем"}],
            current_created_at=1000.0,
            mode="modulate",
        )
    )
    assert outcome.should_reply is False
    assert outcome.reason == "disabled"


def test_decide_ambient_reply_gate_and_fallback(monkeypatch):
    monkeypatch.setattr(state, "random_reply_chance", 100)
    token = state.record_group_activity(-100)
    history = [{"role": "user", "author_name": "Миша", "content": "[User: Миша] [Message: обсудим завтрашний митап]"}]

    async def fake_eval(**kwargs):
        return DecisionResponse(
            answers={
                "should_stay_out": NoulAnswer(0.85, 0.85),
                "good_hook": NoulAnswer(0.50, 0.50),
                "implicit_followup": NoulAnswer(0.05, 0.95),
            },
            usage=DecisionUsage(40),
        )

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", fake_eval)
    gated = asyncio.run(
        decide_ambient_reply(
            chat_id=-100,
            activity_token=token,
            previous_history=[],
            history_with_current=history,
            current_created_at=1000.0,
            mode="gate",
        )
    )
    assert gated.should_reply is False
    assert gated.reason == "stay_out"

    async def boom(**kwargs):
        raise DecisionTransientError("timeout")

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", boom)
    monkeypatch.setattr(ambient_decision.random, "random", lambda: 0.0)
    fallback = asyncio.run(
        decide_ambient_reply(
            chat_id=-100,
            activity_token=token,
            previous_history=[],
            history_with_current=history,
            current_created_at=1000.0,
            mode="modulate",
        )
    )
    assert fallback.should_reply is True
    assert fallback.reason == "fallback"


def test_process_buffered_messages_releases_turn_lock_and_drops_stale_ambient(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(message_queue, "RANDOM_REPLY_DECISION_MODE", "modulate")
    monkeypatch.setattr(handlers, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers, "is_bot_mentioned", lambda *args: (False, ""))
    monkeypatch.setattr(handlers, "enqueue_memory_source", lambda **kwargs: None)
    monkeypatch.setattr(handlers, "release_memory_sources", lambda source_ids: None)

    lock_was_free_during_decision = False
    llm_called = False

    async def fake_decide_ambient(**kwargs):
        nonlocal lock_was_free_during_decision
        lock_was_free_during_decision = not state.get_turn_lock("group_-100").locked()
        # Simulate new group activity arriving while Decisions HTTP call is in flight.
        state.record_group_activity(-100)
        return AmbientDecisionOutcome(True, "modulated", 20.0, 50.0)

    async def fake_llm(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        return TurnOutcome.DELIVERED

    monkeypatch.setattr(handlers, "decide_ambient_reply", fake_decide_ambient)
    monkeypatch.setattr(handlers, "send_llm_request", fake_llm)
    monkeypatch.setattr(state, "random_reply_chance", 20)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-100, type="supergroup"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(
            message_id=777, date=None, forward_origin=None, reply_to_message=None
        ),
    )

    async def run():
        await handlers.queue_message(
            update, SimpleNamespace(), "кто-нибудь видел новый релиз python?"
        )
        await state.message_buffer["-100_42"]["task"]

    asyncio.run(run())
    assert lock_was_free_during_decision is True
    assert llm_called is False
    assert not state.get_turn_lock("group_-100").locked()
    assert -100 not in state.bot_presence_started_at


def test_ambient_delivery_does_not_refresh_bot_presence(monkeypatch, isolated_db):
    monkeypatch.setattr(message_queue, "RANDOM_REPLY_DECISION_MODE", "modulate")
    monkeypatch.setattr(handlers, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers, "is_bot_mentioned", lambda *args: (False, ""))
    monkeypatch.setattr(handlers, "enqueue_memory_source", lambda **kwargs: None)
    monkeypatch.setattr(handlers, "release_memory_sources", lambda source_ids: None)
    monkeypatch.setattr(state, "random_reply_chance", 20)

    llm_called = False

    async def fake_decide_ambient(**kwargs):
        return AmbientDecisionOutcome(True, "modulated", 20.0, 50.0)

    async def fake_llm(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        return TurnOutcome.DELIVERED

    monkeypatch.setattr(handlers, "decide_ambient_reply", fake_decide_ambient)
    monkeypatch.setattr(handlers, "send_llm_request", fake_llm)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-200, type="supergroup"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(
            message_id=778, date=None, forward_origin=None, reply_to_message=None
        ),
    )

    async def run():
        await handlers.queue_message(
            update, SimpleNamespace(), "ну и жара сегодня на улице"
        )
        await state.message_buffer["-200_42"]["task"]

    asyncio.run(run())
    assert llm_called is True
    assert -200 not in state.bot_presence_started_at
    assert -200 in state.random_reply_cooldown
    assert time.monotonic() - state.random_reply_cooldown[-200] < 5.0
