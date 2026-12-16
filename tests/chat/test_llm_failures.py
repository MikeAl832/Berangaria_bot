import asyncio
import copy
import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from telegram.error import BadRequest, TimedOut

from berangaria.analytics import store as analytics_store
from berangaria.chat import llm_client, summarization
from berangaria.chat.chat_actions import CHAT_ACTION_REFRESH_SECONDS
from berangaria.chat.streaming import StreamedCompletionResponse
from berangaria.chat.turn_outcome import TurnOutcome
from berangaria.core import http_pool, state
from berangaria.memory import store as memory_store


def _record_transport_retry_sleeps(sleeps, *, budget=3, message="transport retry budget was reset"):
    """Count LLM backoff sleeps without treating typing-heartbeat pauses as retries.

    ``monkeypatch.setattr(llm_client.asyncio, "sleep", ...)`` replaces the
    process-wide ``asyncio.sleep``. ChatActionHeartbeat uses the same function
    for its refresh interval; parking that wait until cancel keeps the
    heartbeat from looking like a third transport retry.
    """

    async def fake_sleep(seconds):
        if seconds == CHAT_ACTION_REFRESH_SECONDS:
            await asyncio.Event().wait()
            return
        sleeps.append(seconds)
        assert len(sleeps) < budget, message

    return fake_sleep


class _Response:
    def __init__(self, status_code, payload=None, text="", headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._payload


def _client_returning(response):
    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            return response

    return Client


def test_rate_limit_backoff_honors_header_and_grows_without_one(monkeypatch):
    monkeypatch.setattr(llm_client.random, "uniform", lambda low, high: 1.0)

    assert llm_client._rate_limit_retry_delay(
        _Response(429, headers={"Retry-After": "17"}), 4
    ) == (17.0, "retry-after")
    assert [
        llm_client._rate_limit_retry_delay(_Response(429), failure)[0]
        for failure in range(1, 5)
    ] == [5.0, 10.0, 20.0, 30.0]


def test_provider_error_summary_is_compact_and_structured():
    response = _Response(429, {
        "id": "gen-rate-1",
        "error": {
            "message": "Rate limit\nexceeded " + ("x" * 300),
            "metadata": {
                "error_type": "rate_limit_exceeded",
                "provider_code": "rate_limited",
            },
        },
    })

    summary = llm_client._provider_error_summary(response)

    assert summary["generation_id"] == "gen-rate-1"
    assert summary["error_type"] == "rate_limit_exceeded"
    assert summary["provider_code"] == "rate_limited"
    assert "\n" not in summary["message"]
    assert len(summary["message"]) == 160


class _Message:
    message_id = 10
    message_thread_id = None

    def __init__(self):
        self.replies = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class _Chat:
    id = 100
    type = "private"


class _Update:
    def __init__(self):
        self.message = _Message()
        self.effective_chat = _Chat()


class _FailingBot:
    async def send_message(self, **kwargs):
        raise RuntimeError("telegram unavailable")


class _SuccessfulBot:
    def __init__(self):
        self.drafts = []
        self.messages = []

    async def send_message_draft(self, **kwargs):
        self.drafts.append(kwargs)

    async def send_message(self, **kwargs):
        self.messages.append(kwargs)
        return type("SentMessage", (), {"message_id": 99})()


class _Context:
    def __init__(self, bot):
        self.bot = bot


def test_ambient_empty_reply_stays_silent_without_retry(monkeypatch, tmp_path):
    posts = []
    empty = _Response(200, {
        "choices": [{"finish_reason": "stop", "message": {"content": ""}}],
        "usage": {},
    })
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [empty]),
    )
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "group_-1"
    history = [{"role": "user", "content": "[Message: привет всем]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, False,
    ))

    assert outcome is TurnOutcome.SILENT
    assert len(posts) == 1
    assert posts[0]["messages"][-1]["role"] != "system"
    assert [entry["role"] for entry in history] == ["user"]
    assert bot.messages == []


def test_failed_delivery_does_not_create_ghost_assistant(monkeypatch):
    response = _Response(200, {
        "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
        "usage": {},
    })
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    with pytest.raises(llm_client.ReplyDeliveryError):
        asyncio.run(llm_client.send_llm_request(
            _Update(), _Context(_FailingBot()), key, history, "Миша", 1, True,
        ))

    assert [entry["role"] for entry in history] == ["user"]


def test_api_400_preserves_persisted_history(monkeypatch, tmp_path):
    response = _Response(400, text="bad context")
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    key = "private_1"
    history = [{"role": "user", "content": "[Message: сломано]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)
    state.init_db()
    state.save_history(key)

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_FailingBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert [entry["role"] for entry in history] == ["user"]
    state.histories.clear()
    state.load_all_histories()
    assert state.histories[key] == history


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_terminal_http_error_returns_failed_without_assistant(
    monkeypatch, isolated_db, status_code,
):
    posts = []
    sleeps = []

    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 3)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(
        llm_client.asyncio,
        "sleep",
        _record_transport_retry_sleeps(sleeps),
    )
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient",
        _sequenced_client(posts, [_Response(status_code)]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _Update()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 3
    assert len(sleeps) == 2
    assert len(update.message.replies) == 1
    assert [entry["role"] for entry in history] == ["user"]


@pytest.mark.parametrize("body", [
    "not JSON", "null", "[]", "42", "{}",
    '{"choices": []}', '{"choices": {"0": {}}}',
    '{"choices": [null]}', '{"choices": [[]]}',
    '{"choices": [{}]}', '{"choices": [{"message": null}]}',
    '{"choices": [{"message": []}]}',
])
def test_malformed_http_200_exhausts_retry_budget(monkeypatch, isolated_db, body):
    posts = []
    sleeps = []

    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 3)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(
        llm_client.asyncio,
        "sleep",
        _record_transport_retry_sleeps(
            sleeps,
            message="malformed response reset the retry budget",
        ),
    )
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient",
        _sequenced_client(posts, [llm_client.httpx.Response(200, text=body)]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _Update()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 3
    assert sleeps == [1, 2]
    assert len(update.message.replies) == 1
    assert [entry["role"] for entry in history] == ["user"]


def test_direct_empty_reply_returns_failed(monkeypatch, isolated_db):
    posts = []
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient",
        _sequenced_client(posts, [_Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"content": ""}}],
        })]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 1
    assert bot.messages == []
    assert [entry["role"] for entry in history] == ["user"]


def test_streaming_preview_finishes_with_persisted_delivery(monkeypatch, tmp_path):
    reasoning_details = [{
        "type": "reasoning.encrypted",
        "data": "opaque-state",
        "id": "reasoning-1",
        "format": "xai-responses-v1",
        "index": 0,
    }]
    payloads = []
    captured_headers = []

    async def fake_stream(client, url, *, payload, headers, on_content):
        payloads.append(copy.deepcopy(payload))
        captured_headers.append(dict(headers))
        await on_content("потоковый ответ")
        return StreamedCompletionResponse(
            status_code=200,
            data={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "потоковый ответ",
                        "reasoning_details": reasoning_details,
                    },
                }],
                "usage": {},
            },
        )

    response = _Response(500)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", True)
    monkeypatch.setattr(llm_client, "STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(llm_client, "STREAM_PREVIEW_MIN_CHARS", 1)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
        "provider_sent": False,
    }]
    state.histories[key] = history
    state.chat_tokens.pop(key, None)
    bot = _SuccessfulBot()

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert bot.drafts[0]["text"] == ""
    assert bot.drafts[-1]["text"] == "потоковый ответ"
    assert bot.messages[0]["text"] == "потоковый ответ"
    assert history[-1]["role"] == "assistant"
    assert history[-1]["content"] == "потоковый ответ"
    assert history[-1]["reasoning_details"] == reasoning_details
    assert history[-1]["reasoning_details"] is not reasoning_details
    assert history[-1]["mid"] == 99
    assert history[0]["provider_sent"] is True
    assert history[-1]["provider_sent"] is False
    assert payloads[0]["session_id"]
    assert payloads[0]["session_id"] == captured_headers[0]["x-session-id"]
    assert payloads[0]["provider"] == llm_client.OPENROUTER_PROVIDER

    state.histories.clear()
    state.load_all_histories()
    restored = state.histories[key][-1]
    assert restored["reasoning_details"] == reasoning_details
    assert llm_client._render_history_for_api([restored]) == [{
        "role": "assistant",
        "content": "потоковый ответ",
        "reasoning_details": reasoning_details,
    }]


def test_confirmed_reply_and_usage_are_recorded(monkeypatch, tmp_path, caplog):
    response = _Response(200, {
        "id": "gen-meta-1",
        "provider": "Meta",
        "model": "meta/muse-spark-1.3-20260902",
        "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {
                "cached_tokens": 80,
                "cache_write_tokens": 10,
            },
            "cost": 0.000321,
        },
    })
    caplog.set_level(logging.INFO, logger="berangaria.chat.llm_client")
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
        "author_id": 1,
        "author_name": "Миша",
    }]
    state.histories[key] = history

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    overview = analytics_store.get_overview("all", chat_id=100)
    assert overview["requests"] == 1
    assert overview["cost_microusd"] == 321
    assert overview["assistant_replies"] == 1
    leaders = analytics_store.get_leaderboards("all", chat_id=100)
    assert leaders["replies"][0]["user_id"] == 1
    assert leaders["cost"][0]["value"] == 321
    assert "provider=Meta model=meta/muse-spark-1.3-20260902" in caplog.text


def test_unexpected_openrouter_provider_alerts_owner_when_pinned(monkeypatch, tmp_path):
    response = _Response(200, {
        "id": "gen-wrong-provider-1",
        "provider": "Other",
        "model": "deepseek/deepseek-chat",
        "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
        "usage": {},
    })
    alerts = []

    async def fake_notify_owner(bot, *, category, message, error=None):
        alerts.append({"category": category, "message": message, "error": error})
        return True

    monkeypatch.setattr(llm_client, "CHAT_PROVIDER", "openrouter")
    monkeypatch.setattr(llm_client, "OPENROUTER_PROVIDER", {"only": ["deepseek"]})
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(llm_client.alerts, "notify_owner", fake_notify_owner)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
    }]
    state.histories[key] = history

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert len(alerts) == 1
    assert alerts[0]["category"] == "LLM routing provider"
    assert "provider=Other" in alerts[0]["message"]
    assert "deepseek" in alerts[0]["message"]
    assert "generation=gen-wrong-provider-1" in alerts[0]["message"]


def test_openrouter_provider_pin_matches_variant_tag_and_display_name(monkeypatch, tmp_path):
    response = _Response(200, {
        "id": "gen-flex-ok-1",
        "provider": "Google AI Studio",
        "model": "google/gemini-4-hydrogen",
        "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
        "usage": {},
    })
    alerts = []

    async def fake_notify_owner(bot, *, category, message, error=None):
        alerts.append({"category": category, "message": message, "error": error})
        return True

    monkeypatch.setattr(llm_client, "CHAT_PROVIDER", "openrouter")
    monkeypatch.setattr(
        llm_client,
        "OPENROUTER_PROVIDER",
        {"only": ["google-ai-studio/flex"], "allow_fallbacks": False},
    )
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(llm_client.alerts, "notify_owner", fake_notify_owner)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
    }]
    state.histories[key] = history

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert alerts == []


def test_telegram_cleanup_does_not_change_provider_history(monkeypatch, tmp_path):
    response = _Response(200, {
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Сырая точка."},
        }],
        "usage": {},
    })
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
    }]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)
    bot = _SuccessfulBot()

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert bot.messages[0]["text"] == "Сырая точка"
    assert history[-1]["content"] == "Сырая точка"
    assert history[-1]["provider_messages"] == [{
        "role": "assistant",
        "content": "Сырая точка.",
    }]
    assert llm_client._render_history_for_api(history)[-1] == {
        "role": "assistant",
        "content": "Сырая точка.",
    }

    state.histories.clear()
    state.load_all_histories()
    restored = state.histories[key][-1]
    assert restored["content"] == "Сырая точка"
    assert restored["provider_messages"][0]["content"] == "Сырая точка."


def test_terminal_reply_failure_does_not_resend_unanswered_tool_calls(
    monkeypatch, tmp_path
):
    """reply_to_message терминальный: payload уже содержит tool_calls без ответов.

    Сбой при подготовке текста не должен уйти в общий retry — иначе такой payload
    переотправляется, DeepSeek отвечает 400, и ветка очистки стирает историю чата.
    """
    posts = []

    class CountingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            posts.append(kwargs.get("json"))
            return _Response(200, {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "reply_to_message",
                                "arguments": '{"id": 1, "text": "ответ"}',
                            },
                        }],
                    },
                }],
                "usage": {},
            })

    def exploding_clean_reply(text):
        raise TypeError("expected string or bytes-like object")

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", CountingClient)
    monkeypatch.setattr(llm_client, "_clean_reply", exploding_clean_reply)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    # Ровно один запрос: ход завершён на месте, а не отправлен в retry-цикл.
    assert len(posts) == 1
    # История цела — ни призрачного assistant, ни очистки.
    assert [entry["role"] for entry in history] == ["user"]
    assert state.histories[key] == history


def test_non_string_tool_reply_text_keeps_history(monkeypatch, tmp_path):
    """Сквозная проверка: нестроковый `text` от модели не роняет ход."""
    posts = []

    class CountingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            posts.append(kwargs.get("json"))
            return _Response(200, {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "reply_to_message",
                                "arguments": '{"id": 1, "text": 42}',
                            },
                        }],
                    },
                }],
                "usage": {},
            })

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", CountingClient)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)
    bot = _SuccessfulBot()

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert len(posts) == 1
    # Пустой текст — отправлять нечего, «42» в чат не уходит.
    assert bot.messages == []
    assert [entry["role"] for entry in history] == ["user"]


def test_group_streaming_does_not_leave_partial_message_after_ambiguous_timeout(
    monkeypatch, tmp_path
):
    async def fake_stream(client, url, *, payload, headers, on_content):
        await on_content("оборванный preview")
        return StreamedCompletionResponse(
            status_code=200,
            data={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "полный ответ"},
                }],
                "usage": {},
            },
        )

    class AmbiguousTimeoutMessage(_Message):
        async def reply_text(self, text, **kwargs):
            self.replies.append(text)
            raise TimeoutError("Telegram accepted the message but timed out")

    response = _Response(500)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", True)
    monkeypatch.setattr(llm_client, "STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(llm_client, "STREAM_PREVIEW_MIN_CHARS", 1)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "group_-100"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    state.chat_tokens.pop(key, None)
    bot = _SuccessfulBot()
    update = _Update()
    update.effective_chat.type = "supergroup"
    update.message = AmbiguousTimeoutMessage()

    asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, True,
    ))

    assert update.message.replies == []
    assert [message["text"] for message in bot.messages] == ["полный ответ"]
    assert history[-1]["content"] == "полный ответ"


def _sequenced_client(posts, responses):
    """A client that returns canned responses in order and records the payloads."""

    class SequencedClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            posts.append(kwargs.get("json"))
            return responses[min(len(posts) - 1, len(responses) - 1)]

    return SequencedClient


def _tool_call_response(name, arguments):
    return _Response(200, {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            },
        }],
        "usage": {},
    })


class _ReactingBot(_SuccessfulBot):
    def __init__(self):
        super().__init__()
        self.reactions = []

    async def set_message_reaction(self, **kwargs):
        self.reactions.append(kwargs)


def _run_turn_with_tool(monkeypatch, tmp_path, name, arguments):
    posts = []
    responses = [
        _tool_call_response(name, arguments),
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
            "usage": {},
        }),
    ]
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_ReactingBot()), key, history, "Миша", 1, True,
    ))
    assert len(posts) == 2, posts
    return posts, history


def test_reaction_round_keeps_the_warm_temperature(monkeypatch, tmp_path):
    """Tool rounds retain the shipped Muse sampling parameters."""
    posts, _ = _run_turn_with_tool(
        monkeypatch, tmp_path, "react_to_message", '{"emoji": "\\ud83d\\udd25"}'
    )
    assert posts[1]["temperature"] == llm_client.GENERATION_PARAMS["temperature"]


def test_search_round_keeps_temperature_when_reasoning_is_on(monkeypatch, tmp_path):
    """Grounded Muse rounds keep the same temperature and reasoning baseline."""
    from berangaria.tools import dispatch as tool_handlers

    monkeypatch.setattr(
        tool_handlers, "web_search",
        lambda query, max_results=5, timelimit=None, region="ru-ru": "1. факт\nтекст\nhttps://e.com",
    )
    posts, history = _run_turn_with_tool(
        monkeypatch, tmp_path, "web_search", '{"query": "курс евро"}'
    )
    assert posts[1]["temperature"] == llm_client.GENERATION_PARAMS["temperature"]
    assert posts[1]["reasoning"] == llm_client.GENERATION_PARAMS["reasoning"]
    provider_messages = history[-1]["provider_messages"]
    assert [message["role"] for message in provider_messages] == [
        "assistant", "tool", "assistant",
    ]
    assert provider_messages[0]["tool_calls"][0]["function"]["name"] == "web_search"
    assert provider_messages[1]["tool_call_id"] == "call_1"
    assert provider_messages[-1]["content"] == "ответ"

def test_exhausted_read_url_keeps_static_tools_and_refuses_overflow(monkeypatch, tmp_path):
    from berangaria.tools import dispatch as tool_handlers

    calls = {"n": 0}

    def fake_read_url(url):
        calls["n"] += 1
        return f"page {url}"

    posts = []
    responses = [
        _tool_call_response("read_url", '{"url": "https://e.com/1"}'),
        _tool_call_response("read_url", '{"url": "https://e.com/2"}'),
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
            "usage": {},
        }),
    ]
    monkeypatch.setattr(tool_handlers, "READ_URL_MAX_PER_TURN", 1)
    monkeypatch.setattr(tool_handlers, "WEB_TOOL_MAX_PER_TURN", 6)
    monkeypatch.setattr(tool_handlers, "read_url", fake_read_url)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: ссылка]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert calls["n"] == 1
    assert len(posts) == 3
    assert posts[0]["tools"] == posts[1]["tools"] == posts[2]["tools"]
    tool_names = {tool["function"]["name"] for tool in posts[1]["tools"]}
    assert {"read_url", "web_search"} <= tool_names
    refusal = next(
        m["content"]
        for m in posts[2]["messages"]
        if m.get("role") == "tool" and "Не открывай новые ссылки" in m.get("content", "")
    )
    assert "Лимит чтения страниц" in refusal


def test_exhausted_combined_web_budget_preserves_addressed_terminal_tools(monkeypatch, tmp_path):
    from berangaria.tools import dispatch as tool_handlers

    posts = []
    responses = [
        _tool_call_response("web_search", '{"query": "курс евро"}'),
        _tool_call_response("read_url", '{"url": "https://e.com"}'),
        _tool_call_response(
            "send_messages", '{"messages": [{"text": "ответ", "reply_to": 1}]}',
        ),
    ]
    monkeypatch.setattr(tool_handlers, "WEB_SEARCH_MAX_PER_TURN", 1)
    monkeypatch.setattr(tool_handlers, "READ_URL_MAX_PER_TURN", 1)
    monkeypatch.setattr(tool_handlers, "WEB_TOOL_MAX_PER_TURN", 2)
    monkeypatch.setattr(
        tool_handlers,
        "web_search",
        lambda query, max_results=5, timelimit=None, region="ru-ru": "1. факт",
    )
    monkeypatch.setattr(tool_handlers, "read_url", lambda url: "page")
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: курс евро]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    bot = _SuccessfulBot()
    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(posts) == 3
    assert all(post.get("tool_choice") != "none" for post in posts)
    assert posts[0]["tools"] == posts[1]["tools"] == posts[2]["tools"]
    final_tool_names = {
        tool["function"]["name"] for tool in posts[2]["tools"]
    }
    initial_tool_names = {tool["function"]["name"] for tool in posts[0]["tools"]}
    assert final_tool_names == initial_tool_names
    assert {"send_messages", "reply_to_message"} <= final_tool_names
    assert [message["text"] for message in bot.messages] == ["ответ"]
    assert bot.messages[0]["reply_to_message_id"] == 10
    assert history[-1]["content"] == "ответ"
    assert history[-1]["telegram_messages"] == [
        {"text": "ответ", "mid": 99, "reply_mid": 10, "reply_sid": 1},
    ]


class _AddressedBot(_SuccessfulBot):
    def __init__(self, *, failure=None):
        super().__init__()
        self.failure = failure

    async def send_message(self, **kwargs):
        self.messages.append(kwargs)
        if self.failure is not None and len(self.messages) == 2:
            raise self.failure
        return SimpleNamespace(message_id=700 + len(self.messages))


@pytest.fixture
def addressed_turn(monkeypatch, isolated_db):
    """Exercise real dispatch, delivery and SQLite persistence with fake I/O."""
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client, "_multi_message_delay_seconds", lambda *a, **kw: 0)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "group_100"
    history = [
        {"role": "user", "content": "[Message: Первый вопрос]", "sid": 1, "mid": 42},
        {"role": "user", "content": "[Message: Второй вопрос]", "sid": 2, "mid": 43},
        {"role": "user", "content": "[Message: Беран, ответь]", "sid": 3, "mid": 10},
    ]
    state.histories[key] = history
    update = _Update()
    update.effective_chat.type = "supergroup"

    def run(batches, *, bot=None):
        posts = []
        responses = []
        for index, batch in enumerate(batches):
            response = _tool_call_response(
                "send_messages", json.dumps({"messages": batch}, ensure_ascii=False),
            )
            response.json()["choices"][0]["message"]["tool_calls"][0]["id"] = f"batch_{index}"
            responses.append(response)
        monkeypatch.setattr(
            llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses),
        )
        bot = bot if bot is not None else _AddressedBot()
        outcome = asyncio.run(llm_client.send_llm_request(
            update, _Context(bot), key, history, "Миша", 1, True,
        ))
        assert outcome is TurnOutcome.DELIVERED
        assert len(posts) == len(responses), "terminal delivery must not retry the LLM turn"
        assert len(history) == 4
        entry = copy.deepcopy(history[-1])
        assert entry["role"] == "assistant"
        state.histories.clear()
        state.load_all_histories()
        assert state.histories[key][-1] == entry
        return posts, bot, entry

    return run


@pytest.mark.parametrize("count", [1, 2, 5])
def test_structured_send_messages_preserves_independent_targets(addressed_turn, count):
    batch = [
        {"text": f"Ответ {index}.", "reply_to": 1 + index % 2}
        for index in range(count)
    ]

    _, bot, entry = addressed_turn([batch])

    texts = [f"Ответ {index}" for index in range(count)]
    targets = [42 + index % 2 for index in range(count)]
    assert [message["text"] for message in bot.messages] == texts
    assert [message["reply_to_message_id"] for message in bot.messages] == targets
    assert all(message["allow_sending_without_reply"] is True for message in bot.messages)
    assert entry["content"] == "\n".join(texts)
    assert entry["mid"] == 701
    assert entry["telegram_messages"] == [
        {"text": text, "mid": 701 + index, "reply_mid": targets[index],
         "reply_sid": batch[index]["reply_to"]}
        for index, text in enumerate(texts)
    ]
    trace = entry["provider_messages"]
    assert [message["role"] for message in trace] == ["assistant", "tool"]
    assert json.loads(trace[0]["tool_calls"][0]["function"]["arguments"])["messages"] == batch
    assert trace[-1]["tool_call_id"] == "batch_0"
    assert f"подтвердил первые {count} из {count}" in trace[-1]["content"]
    assert "Не подтверждено: 0" in trace[-1]["content"]
    assert llm_client._render_history_for_api([entry]) == trace
    overview = analytics_store.get_overview("all", chat_id=100)
    assert overview["assistant_replies"] == 1, "one delivered turn, not one per bubble"


def test_structured_send_messages_omitted_target_stays_standalone_when_mentioned(addressed_turn):
    _, bot, entry = addressed_turn([[
        {"text": "Общее начало"},
        {"text": "Первому", "reply_to": 1},
        {"text": "Общий конец"},
    ]])

    assert [message["text"] for message in bot.messages] == [
        "Общее начало", "Первому", "Общий конец",
    ]
    for index in (0, 2):
        assert "reply_to_message_id" not in bot.messages[index]
        assert "allow_sending_without_reply" not in bot.messages[index]
        assert entry["telegram_messages"][index]["reply_mid"] is None
        assert entry["telegram_messages"][index]["reply_sid"] is None
    assert bot.messages[1]["reply_to_message_id"] == 42
    assert entry["telegram_messages"][1]["reply_sid"] == 1


@pytest.mark.parametrize("error", [TimedOut(), BadRequest("Message to be replied not found")])
def test_structured_send_messages_partial_failure_persists_only_confirmed(addressed_turn, error):
    batch = [
        {"text": "Подтверждённый ответ.", "reply_to": 1},
        {"text": "Неподтверждённый ответ", "reply_to": 2},
        {"text": "Не отправлять"},
    ]
    _, bot, entry = addressed_turn([batch], bot=_AddressedBot(failure=error))

    assert len(bot.messages) == 2
    assert [message["reply_to_message_id"] for message in bot.messages] == [42, 43]
    assert entry["content"] == "Подтверждённый ответ"
    assert entry["mid"] == 701
    assert entry["telegram_messages"] == [
        {"text": "Подтверждённый ответ", "mid": 701, "reply_mid": 42, "reply_sid": 1},
    ]
    trace = entry["provider_messages"]
    assert [message["role"] for message in trace] == ["assistant", "tool"]
    # The exact attempted batch remains provider state, not confirmed display text.
    assert json.loads(trace[0]["tool_calls"][0]["function"]["arguments"])["messages"] == batch
    result = trace[-1]
    assert result["tool_call_id"] == "batch_0"
    assert "подтвердил первые 1 из 3" in result["content"]
    assert "Не подтверждено: 2" in result["content"]
    assert "Сообщения доставлены в Telegram" not in result["content"]
    assert llm_client._render_history_for_api([entry]) == trace


def test_bubble_cleaned_to_nothing_does_not_break_the_rest(
    addressed_turn, monkeypatch,
):
    original_clean = llm_client._clean_reply

    def drop_first(text):
        cleaned = original_clean(text)
        return "" if cleaned == "Пустой" else cleaned

    monkeypatch.setattr(llm_client, "_clean_reply", drop_first)

    _, bot, entry = addressed_turn([[
        {"text": "Пустой"},
        {"text": "Второй ответ", "reply_to": 2},
    ]])

    assert [message["text"] for message in bot.messages] == ["Второй ответ"]
    assert bot.messages[0]["reply_to_message_id"] == 43
    assert entry["telegram_messages"] == [
        {"text": "Второй ответ", "mid": 701, "reply_mid": 43, "reply_sid": 2},
    ]


def test_structured_send_messages_invalid_target_errors_before_send_then_corrects(
    addressed_turn, monkeypatch,
):
    posts_at_send = []
    original_dispatch = llm_client.dispatch_tool_call

    async def checked_dispatch(turn, payload_messages, update, context, tool_call, *args):
        if tool_call["id"] == "batch_1":
            assert context.bot.messages == [], "invalid batch must not partially send"
            error = payload_messages[-2]
            assert error["role"] == "tool"
            assert error["tool_call_id"] == "batch_0"
            assert "reply_to" in error["content"]
            posts_at_send.append("correction")
        return await original_dispatch(turn, payload_messages, update, context, tool_call, *args)

    monkeypatch.setattr(llm_client, "dispatch_tool_call", checked_dispatch)
    invalid = [{"text": "Не отправлять", "reply_to": 1},
               {"text": "Неверная цель", "reply_to": 999}]
    corrected = [{"text": "Исправлено", "reply_to": 2}]

    _, bot, entry = addressed_turn([invalid, corrected])

    assert posts_at_send == ["correction"]
    assert [message["text"] for message in bot.messages] == ["Исправлено"]
    assert bot.messages[0]["reply_to_message_id"] == 43
    assert entry["content"] == "Исправлено"
    assert entry["telegram_messages"] == [
        {"text": "Исправлено", "mid": 701, "reply_mid": 43, "reply_sid": 2},
    ]
    trace = entry["provider_messages"]
    assert [message["role"] for message in trace] == ["assistant", "tool", "assistant", "tool"]
    assert trace[1]["tool_call_id"] == "batch_0"
    assert "reply_to" in trace[1]["content"]
    assert trace[3]["tool_call_id"] == "batch_1"
    assert "Не подтверждено: 0" in trace[3]["content"]
    assert llm_client._render_history_for_api([entry]) == trace


def test_successful_tool_round_resets_transport_retry_budget(monkeypatch, tmp_path, caplog):
    from berangaria.tools import dispatch as tool_handlers

    caplog.set_level(logging.WARNING, logger="berangaria.chat.llm_client")
    posts = []
    rate_limits = [
        _Response(429, {
            "id": f"gen-rate-{index}",
            "error": {
                "code": 429,
                "message": "Rate limit exceeded",
                "metadata": {
                    "error_type": "rate_limit_exceeded",
                    "provider_code": "rate_limited",
                },
            },
        })
        for index in range(5)
    ]
    responses = [
        rate_limits[0],
        _tool_call_response("web_search", '{"query": "курс евро"}'),
        *rate_limits[1:],
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
            "usage": {},
        }),
    ]
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(
        tool_handlers,
        "web_search",
        lambda query, max_results=5, timelimit=None, region="ru-ru": "1. факт",
    )
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(llm_client.random, "uniform", lambda low, high: 1.0)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: курс евро]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    asyncio.run(llm_client._run_llm_turn(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
        chat_actions=None,
    ))

    assert len(posts) == 7
    assert sleeps == [5.0, 5.0, 10.0, 20.0, 30.0]
    assert history[-1]["content"] == "ответ"
    assert "provider_code=rate_limited" in caplog.text
    assert "tool_rounds=1 web_search=1 read_url=0" in caplog.text
    assert "payload_chars=" in caplog.text


def test_terminal_reply_persists_valid_exact_provider_trace(monkeypatch, tmp_path):
    posts = []
    response = _tool_call_response(
        "reply_to_message",
        '{"id":1,"text":"Адресный ответ."}',
    )
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(posts, [response]),
    )
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
    }]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)
    bot = _SuccessfulBot()

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert len(posts) == 1
    assert bot.messages[0]["text"] == "Адресный ответ"
    assert history[-1]["content"] == "Адресный ответ"
    provider_messages = history[-1]["provider_messages"]
    assert [message["role"] for message in provider_messages] == ["assistant", "tool"]
    assert provider_messages[0]["tool_calls"][0]["function"]["arguments"].endswith(
        '"Адресный ответ."}'
    )
    assert provider_messages[1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "Ответ доставлен в Telegram. Ход завершён.",
    }


def test_streamed_reasoning_details_are_echoed_after_search(monkeypatch, tmp_path):
    from berangaria.tools import dispatch as tool_handlers

    reasoning_details = [
        {
            "type": "reasoning.summary",
            "summary": "Нужно проверить актуальный курс.",
            "id": "reasoning-summary-1",
            "format": "xai-responses-v1",
            "index": 0,
        },
        {
            "type": "reasoning.encrypted",
            "data": "encrypted-part",
            "id": "reasoning-encrypted-1",
            "format": "xai-responses-v1",
            "index": 1,
        },
    ]
    responses = [
        StreamedCompletionResponse(
            status_code=200,
            data={
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_details": reasoning_details,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query":"курс евро"}',
                            },
                        }],
                    },
                }],
                "usage": {},
            },
        ),
        StreamedCompletionResponse(
            status_code=200,
            data={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ответ"},
                }],
                "usage": {},
            },
        ),
    ]
    payloads = []

    async def fake_stream(client, url, *, payload, headers, on_content=None):
        payloads.append(copy.deepcopy(payload))
        return responses[len(payloads) - 1]

    monkeypatch.setattr(
        tool_handlers,
        "web_search",
        lambda query, max_results=5, timelimit=None, region="ru-ru": (
            "1. факт\nтекст\nhttps://e.com"
        ),
    )
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _client_returning(_Response(500)),
    )
    monkeypatch.setattr(llm_client, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", True)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    key = "private_1"
    history = [{"role": "user", "content": "[Message: курс евро]", "sid": 1, "mid": 10}]
    state.histories.clear()
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert len(payloads) == 2
    continuation = payloads[1]["messages"]
    assistant = next(
        message
        for message in continuation
        if message.get("role") == "assistant" and message.get("tool_calls")
    )
    assert assistant["reasoning_details"] == reasoning_details
    assert "reasoning_content" not in assistant
    assert any(message.get("role") == "tool" for message in continuation)
    assert payloads[1]["temperature"] == llm_client.GENERATION_PARAMS["temperature"]


def _assert_valid_provider_trace(trace):
    """Invariant: every assistant tool_call has an immediate matching role=tool result."""
    idx = 0
    while idx < len(trace):
        msg = trace[idx]
        assert msg.get("role") != "tool", f"orphan tool message at {idx}: {trace}"
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            calls = msg["tool_calls"]
            assert isinstance(calls, list) and calls
            call_ids = [call.get("id") for call in calls]
            assert all(isinstance(cid, str) and cid for cid in call_ids)
            idx += 1
            answered = set()
            while idx < len(trace) and trace[idx].get("role") == "tool":
                answered.add(trace[idx].get("tool_call_id"))
                idx += 1
            assert set(call_ids) == answered, (
                f"unanswered tool_calls {set(call_ids) - answered} in {trace}"
            )
            continue
        assert "tool_calls" not in msg, f"empty/stray tool_calls on {msg}"
        idx += 1


def test_nonstreaming_finish_reason_error_retries_without_delivering_or_persisting(
    monkeypatch, isolated_db,
):
    posts = []
    sleeps = []
    bad_response = _Response(200, {
        "choices": [{
            "finish_reason": "error",
            "message": {
                "role": "assistant",
                "content": "обрезанный ответ",
                "tool_calls": [{
                    "id": "call_cut",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query":'},
                }],
            },
        }],
        "usage": {},
    })
    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 2)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.asyncio, "sleep", _record_transport_retry_sleeps(sleeps))
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [bad_response]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()
    update = _Update()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 2
    assert sleeps == [1]
    assert [m for m in bot.messages if m["chat_id"] == update.effective_chat.id] == []
    assert len(update.message.replies) == 1
    assert [entry["role"] for entry in history] == ["user"]


def test_sse_finish_reason_error_falls_back_without_delivering_truncated_text(
    monkeypatch, isolated_db,
):
    """SSE finish_reason='error' must trigger non-streaming fallback, not deliver partial text."""
    stream_lines = [
        'data: {"id":"gen-sse-err","choices":[{"delta":{"content":"обрезанный"}}]}',
        'data: {"id":"gen-sse-err","choices":[{"delta":{},"finish_reason":"error"}]}',
        "data: [DONE]",
    ]
    post_calls = []

    class _StreamResp:
        status_code = 200

        def __init__(self):
            self.headers = {}

        async def aiter_lines(self):
            for line in stream_lines:
                yield line

    class _StreamCtx:
        async def __aenter__(self):
            return _StreamResp()

        async def __aexit__(self, *args):
            return None

    class _FallbackClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def stream(self, *args, **kwargs):
            return _StreamCtx()

        async def post(self, *args, **kwargs):
            post_calls.append(kwargs.get("json"))
            return _Response(200, {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "полный ответ"},
                }],
                "usage": {},
            })

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _FallbackClient)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", True)
    monkeypatch.setattr(llm_client, "STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(llm_client, "STREAM_PREVIEW_MIN_CHARS", 1)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(post_calls) == 1
    chat_messages = [m["text"] for m in bot.messages if m["chat_id"] == 100]
    assert chat_messages == ["полный ответ"]
    assert history[-1]["content"] == "полный ответ"


def test_length_truncated_tool_call_with_text_strips_unanswered_tool_calls(
    monkeypatch, isolated_db,
):
    posts = []
    response = _Response(200, {
        "choices": [{
            "finish_reason": "length",
            "message": {
                "role": "assistant",
                "content": "Часть ответа",
                "tool_calls": [{
                    "id": "call_cut",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query":'},
                }],
            },
        }],
        "usage": {},
    })
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [response]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(bot.messages) == 1
    assert "Часть ответа" in bot.messages[0]["text"]
    trace = history[-1]["provider_messages"]
    _assert_valid_provider_trace(trace)
    assert trace == [{"role": "assistant", "content": "Часть ответа"}]
    rendered = llm_client._render_history_for_api(history)
    assert all("tool_calls" not in msg for msg in rendered)

    state.histories.clear()
    state.load_all_histories()
    _assert_valid_provider_trace(state.histories[key][-1]["provider_messages"])


def test_length_truncated_tool_call_after_reaction_never_persists_unanswered_tool_calls(
    monkeypatch, isolated_db,
):
    posts = []
    responses = [
        _tool_call_response("react_to_message", '{"emoji": "\\ud83d\\udd25"}'),
        _Response(200, {
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_cut",
                        "type": "function",
                        "function": {"name": "reply_to_message", "arguments": '{"text":'},
                    }],
                },
            }],
            "usage": {},
        }),
    ]
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_ReactingBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    trace = history[-1]["provider_messages"]
    _assert_valid_provider_trace(trace)
    assert [msg["role"] for msg in trace] == ["assistant", "tool", "assistant"]
    assert trace[0]["tool_calls"][0]["id"] == "call_1"
    assert trace[1]["tool_call_id"] == "call_1"
    assert trace[2] == {"role": "assistant", "content": ""}


def test_length_truncated_tool_call_without_text_or_actions_does_not_poison_history(
    monkeypatch, isolated_db,
):
    posts = []
    response = _Response(200, {
        "choices": [{
            "finish_reason": "length",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_cut",
                    "type": "function",
                    "function": {"name": "reply_to_message", "arguments": '{"text":'},
                }],
            },
        }],
        "usage": {},
    })
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [response]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert bot.messages == []
    assert [entry["role"] for entry in history] == ["user"]


def test_provider_trace_sanitizer_guarantees_no_unanswered_tool_calls():
    payload = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_ok", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "call_missing", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                {"id": "", "type": "function", "function": {"name": "c", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_ok", "content": "ok"},
        {"role": "tool", "tool_call_id": "call_orphan", "content": "orphan"},
    ]
    final_message = {
        "role": "assistant",
        "content": "финал",
        "tool_calls": [{"id": "call_trailing", "type": "function", "function": {"name": "d", "arguments": "{"}}],
    }

    trace = llm_client._provider_trace_for_history(
        payload,
        0,
        final_message=final_message,
    )

    _assert_valid_provider_trace(trace)
    assert [msg["role"] for msg in trace] == ["assistant", "tool", "assistant"]
    assert [c["id"] for c in trace[0]["tool_calls"]] == ["call_ok"]
    assert trace[1]["tool_call_id"] == "call_ok"
    assert trace[2] == {"role": "assistant", "content": "финал"}


class _BadRequestReplyMessage(_Message):
    async def reply_text(self, text, **kwargs):
        self.replies.append(text)
        raise BadRequest("Message to be replied not found")


def test_max_tool_rounds_with_bad_request_error_reply_terminates_without_loop(
    monkeypatch, isolated_db,
):
    posts = []
    sleeps = []
    sent_alerts = []

    async def fake_notify_owner(bot, *, category, message, error=None):
        sent_alerts.append({"category": category, "message": message})
        return True

    # Unknown tool executes without calling update.message.reply_text,
    # leaving only the MAX_TOOL_ROUNDS error reply to hit BadRequest.
    loop_response = _tool_call_response("unknown_tool", "{}")
    monkeypatch.setattr(llm_client, "MAX_TOOL_ROUNDS", 2)
    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 3)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.asyncio, "sleep", _record_transport_retry_sleeps(sleeps))
    monkeypatch.setattr(llm_client.alerts, "notify_owner", fake_notify_owner)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [loop_response]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _Update()
    update.message = _BadRequestReplyMessage()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 3  # MAX_TOOL_ROUNDS + 1, no retry loop
    assert sleeps == []
    assert [a["category"] for a in sent_alerts] == ["LLM tool loop"]
    assert len(update.message.replies) == 1


def test_http_400_with_bad_request_error_reply_does_not_retry(monkeypatch, isolated_db):
    posts = []
    sleeps = []
    sent_alerts = []

    async def fake_notify_owner(bot, *, category, message, error=None):
        sent_alerts.append({"category": category, "message": message})
        return True

    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 3)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.asyncio, "sleep", _record_transport_retry_sleeps(sleeps))
    monkeypatch.setattr(llm_client.alerts, "notify_owner", fake_notify_owner)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(posts, [_Response(400, text="bad request")]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _Update()
    update.message = _BadRequestReplyMessage()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 1
    assert sleeps == []
    assert [a["category"] for a in sent_alerts] == ["LLM bad request"]
    assert len(update.message.replies) == 1


@pytest.mark.parametrize(
    ("status_code", "expected_alert"),
    [(429, "LLM rate limit"), (500, "LLM API error")],
)
def test_exhausted_http_errors_with_bad_request_reply_do_not_double_alert(
    monkeypatch, isolated_db, status_code, expected_alert,
):
    posts = []
    sleeps = []
    sent_alerts = []

    async def fake_notify_owner(bot, *, category, message, error=None):
        sent_alerts.append({"category": category, "message": message})
        return True

    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 2)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.asyncio, "sleep", _record_transport_retry_sleeps(sleeps))
    monkeypatch.setattr(llm_client.alerts, "notify_owner", fake_notify_owner)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(posts, [_Response(status_code)]),
    )
    key = "private_1"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _Update()
    update.message = _BadRequestReplyMessage()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.FAILED
    assert len(posts) == 2
    assert [a["category"] for a in sent_alerts] == [expected_alert]
    assert len(update.message.replies) == 1


@pytest.mark.parametrize(
    "failure_mode",
    ["400", "429", "500", "timeout", "connect", "max_tool_rounds", "generic"],
)
def test_unmentioned_group_failures_do_not_spam_group_chat(
    monkeypatch, isolated_db, failure_mode,
):
    posts = []
    sleeps = []

    class _RaisingClient:
        def __init__(self, exc):
            self.exc = exc

        def __call__(self, *args, **kwargs):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            posts.append(kwargs.get("json"))
            raise self.exc

    if failure_mode == "400":
        client_factory = _sequenced_client(posts, [_Response(400, text="bad")])
    elif failure_mode == "429":
        client_factory = _sequenced_client(posts, [_Response(429)])
    elif failure_mode == "500":
        client_factory = _sequenced_client(posts, [_Response(500)])
    elif failure_mode == "timeout":
        client_factory = _RaisingClient(llm_client.httpx.ReadTimeout("timed out"))
    elif failure_mode == "connect":
        client_factory = _RaisingClient(llm_client.httpx.ConnectError("refused"))
    elif failure_mode == "max_tool_rounds":
        client_factory = _sequenced_client(
            posts, [_tool_call_response("unknown_tool", "{}")]
        )
    else:
        client_factory = _RaisingClient(RuntimeError("boom"))

    monkeypatch.setattr(llm_client, "MAX_API_RETRIES", 2)
    monkeypatch.setattr(llm_client, "MAX_TOOL_ROUNDS", 1)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.asyncio, "sleep", _record_transport_retry_sleeps(sleeps))
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", client_factory)
    key = "group_-100"
    history = [{"role": "user", "content": "[Message: фоновый чат]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _Update()
    update.effective_chat.type = "supergroup"
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, False,
    ))

    assert outcome is TurnOutcome.FAILED
    assert update.message.replies == []
    assert [m for m in bot.messages if m["chat_id"] == update.effective_chat.id] == []


def test_text_reply_persists_assistant_and_mid_in_single_save(monkeypatch, isolated_db):
    from berangaria.chat import assistant_turn

    save_calls = []
    real_save = assistant_turn.save_history

    def counting_save(save_key):
        save_calls.append(save_key)
        return real_save(save_key)

    response = _Response(200, {
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "одна запись",
                "reasoning_content": "мысль",
            },
        }],
        "usage": {},
    })
    monkeypatch.setattr(assistant_turn, "save_history", counting_save)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _client_returning(response))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "private_1"
    history = [{
        "role": "user",
        "content": "[Message: привет]",
        "sid": 1,
        "mid": 10,
        "provider_sent": True,
    }]
    state.histories[key] = history

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert save_calls == [key]
    assert history[-1]["mid"] == 99
    assert history[-1]["reasoning_content"] == "мысль"


def test_non_sticker_tool_round_does_not_build_provider_trace_eagerly(monkeypatch, isolated_db):
    from berangaria.tools import dispatch as tool_handlers

    trace_calls = []
    real_trace = llm_client._provider_trace_for_history

    def counting_trace(*args, **kwargs):
        trace_calls.append(kwargs)
        return real_trace(*args, **kwargs)

    monkeypatch.setattr(llm_client, "_provider_trace_for_history", counting_trace)
    monkeypatch.setattr(
        tool_handlers,
        "web_search",
        lambda query, max_results=5, timelimit=None, region="ru-ru": "1. факт",
    )
    posts = []
    responses = [
        _tool_call_response("web_search", '{"query": "тест"}'),
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"content": "ответ"}}],
            "usage": {},
        }),
    ]
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses))
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "private_1"
    history = [{"role": "user", "content": "[Message: тест]", "sid": 1, "mid": 10}]
    state.histories[key] = history

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(trace_calls) == 1
    assert trace_calls[0].get("final_message") is not None


def test_memory_rerank_fallback_reuses_filtered_mem0_results(monkeypatch, isolated_db):
    from berangaria.core.decisions import DecisionTransientError

    filter_calls = 0
    real_filter = llm_client._filter_approved_memory_results

    def counting_filter(mem_results, scope):
        nonlocal filter_calls
        filter_calls += 1
        return real_filter(mem_results, scope)

    class _FakeMem0:
        def search(self, query, *, filters, limit):
            return {
                "results": [
                    {"id": "m1", "memory": "Миша использует редактор Helix", "score": 0.9},
                    {"id": "m2", "memory": "Миша любит зелёный чай", "score": 0.85},
                ]
            }

    async def failing_rerank(**kwargs):
        raise DecisionTransientError("timeout")

    key = "private_42"
    for idx, (fact_key, fact) in enumerate(
        [
            ("software.editor", "Миша использует редактор Helix"),
            ("food.drink", "Миша любит зелёный чай"),
        ],
        start=1,
    ):
        state.upsert_memory_fact(
            scope=key,
            subject_id="42",
            fact_key=fact_key,
            fact=fact,
            source_id=idx,
            source_quote=fact,
            source_message_id=idx,
            source_created_at=1_725_000_000.0 + idx,
            mem0_id=f"m{idx}",
        )

    monkeypatch.setattr(llm_client, "MEMORY_RETRIEVAL_RERANK_ENABLED", True)
    monkeypatch.setattr(llm_client, "MEMORY_RETRIEVAL_DIRECT_LIMIT", 1)
    monkeypatch.setattr(llm_client, "_filter_approved_memory_results", counting_filter)
    monkeypatch.setattr(
        llm_client.memory_context, "rerank_facts_with_decisions", failing_rerank
    )
    monkeypatch.setattr(memory_store, "memory", _FakeMem0())
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    posts = []
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(
            posts,
            [_Response(200, {"choices": [{"finish_reason": "stop", "message": {"content": "ок"}}]})],
        ),
    )
    history = [{
        "role": "user",
        "content": "[User: Миша] [Message: какой редактор Helix я использую]",
        "sid": 1,
        "mid": 10,
        "author_name": "Миша",
    }]
    state.histories[key] = history

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 42, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert filter_calls == 1
    assert "Миша использует редактор Helix" in posts[0]["messages"][-1]["content"]


def test_null_content_with_full_debug_logs_does_not_crash_log_response(
    monkeypatch, isolated_db
):
    posts = []
    response = _Response(200, {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": None}}],
        "usage": {},
    })
    monkeypatch.setattr(llm_client, "FULL_DEBUG_LOGS", True)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [response]),
    )
    key = "group_-100"
    history = [{"role": "user", "content": "[Message: фоновый чат]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, False,
    ))

    assert outcome is TurnOutcome.SILENT
    assert len(posts) == 1
    assert bot.messages == []


def test_null_total_tokens_does_not_poison_chat_tokens_on_next_turn(
    monkeypatch, isolated_db
):
    posts = []
    responses = [
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "первый"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": None},
        }),
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "второй"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
        }),
    ]
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses),
    )
    key = "private_null_tokens"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    first = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))
    assert first is TurnOutcome.DELIVERED
    assert state.chat_tokens[key] == 0

    history.append({"role": "user", "content": "[Message: ещё]", "sid": 2, "mid": 11})
    second = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(_SuccessfulBot()), key, history, "Миша", 1, True,
    ))
    assert second is TurnOutcome.DELIVERED
    assert state.chat_tokens[key] == 135


def test_duplicate_terminal_reply_in_one_batch_keeps_first_and_valid_trace(
    monkeypatch, isolated_db
):
    posts = []
    response = _Response(200, {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_first",
                        "type": "function",
                        "function": {
                            "name": "reply_to_message",
                            "arguments": '{"id": 1, "text": "Первый ответ."}',
                        },
                    },
                    {
                        "id": "call_dup",
                        "type": "function",
                        "function": {
                            "name": "reply_to_message",
                            "arguments": '{"id": 1, "text": "Второй лишний."}',
                        },
                    },
                ],
            },
        }],
        "usage": {},
    })
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [response]),
    )
    key = "private_dup_reply"
    history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert [m["text"] for m in bot.messages] == ["Первый ответ"]
    trace = history[-1]["provider_messages"]
    _assert_valid_provider_trace(trace)
    by_id = {m["tool_call_id"]: m["content"] for m in trace if m["role"] == "tool"}
    assert "Ответ доставлен в Telegram" in by_id["call_first"]
    assert "повторный reply_to_message" in by_id["call_dup"]


def test_sticker_then_reply_in_one_batch_refuses_reply_and_delivers_only_sticker(
    monkeypatch, isolated_db
):
    from berangaria.tools import dispatch as tool_handlers

    class _StickerBot(_SuccessfulBot):
        def __init__(self):
            super().__init__()
            self.stickers = []

        async def send_sticker(self, **kwargs):
            self.stickers.append(kwargs)

    posts = []
    response = _Response(200, {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_sticker",
                        "type": "function",
                        "function": {
                            "name": "send_sticker",
                            "arguments": '{"query": "ирония"}',
                        },
                    },
                    {
                        "id": "call_reply",
                        "type": "function",
                        "function": {
                            "name": "reply_to_message",
                            "arguments": '{"id": 1, "text": "Лишний текст"}',
                        },
                    },
                ],
            },
        }],
        "usage": {},
    })
    monkeypatch.setattr(tool_handlers, "STICKER_ENABLED", True)
    monkeypatch.setattr(
        tool_handlers,
        "search_stickers",
        lambda q, n=None: [{"file_id": "stk-1", "description": "ухмылка", "emotion": "ирония", "score": 0.9}],
    )
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, [response]),
    )
    key = "private_sticker_mutex"
    history = [{"role": "user", "content": "[Message: ха]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _StickerBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(bot.stickers) == 1
    assert bot.messages == []
    trace = history[-1]["provider_messages"]
    _assert_valid_provider_trace(trace)
    by_id = {m["tool_call_id"]: m["content"] for m in trace if m["role"] == "tool"}
    assert "Стикер отправлен" in by_id["call_sticker"]
    assert "Стикер уже отправлен" in by_id["call_reply"]


def test_group_mentioned_sticker_auto_replies_and_explicit_id_targets_end_to_end(
    monkeypatch, isolated_db
):
    from berangaria.tools import dispatch as tool_handlers

    class _StickerBot(_SuccessfulBot):
        def __init__(self):
            super().__init__()
            self.stickers = []

        async def send_sticker(self, **kwargs):
            self.stickers.append(kwargs)

    monkeypatch.setattr(tool_handlers, "STICKER_ENABLED", True)
    monkeypatch.setattr(
        tool_handlers,
        "search_stickers",
        lambda q, n=None: [
            {"file_id": "stk-1", "description": "ухмылка", "emotion": "ирония", "score": 0.9}
        ],
    )
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)

    # 1) Group + mentioned + omitted id -> auto-replies to update.message.message_id
    posts = []
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(posts, [_tool_call_response("send_sticker", '{"query": "ирония"}')]),
    )
    key = "group_sticker_auto"
    history = [
        {"role": "user", "content": "[Message: старое]", "sid": 1, "mid": 42},
        {"role": "user", "content": "[Message: Бер, ну?]", "sid": 2, "mid": 10},
    ]
    state.histories[key] = history
    update = _Update()
    update.effective_chat.type = "supergroup"
    bot = _StickerBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, True,
    ))
    assert outcome is TurnOutcome.DELIVERED
    assert bot.stickers[0]["reply_to_message_id"] == 10
    assert bot.stickers[0]["allow_sending_without_reply"] is True
    assert history[-1]["stickers"] == [{"desc": "ухмылка", "emotion": "ирония", "on_sid": 2}]

    # 2) Explicit id=1 overrides default and targets earlier message mid=42
    posts_explicit = []
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(
            posts_explicit,
            [_tool_call_response("send_sticker", '{"query": "ирония", "id": 1}')],
        ),
    )
    key2 = "group_sticker_explicit"
    history2 = [
        {"role": "user", "content": "[Message: старое]", "sid": 1, "mid": 42},
        {"role": "user", "content": "[Message: Бер, ну?]", "sid": 2, "mid": 10},
    ]
    state.histories[key2] = history2
    bot2 = _StickerBot()

    outcome2 = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot2), key2, history2, "Миша", 1, True,
    ))
    assert outcome2 is TurnOutcome.DELIVERED
    assert bot2.stickers[0]["reply_to_message_id"] == 42
    assert history2[-1]["stickers"] == [{"desc": "ухмылка", "emotion": "ирония", "on_sid": 1}]


def test_structured_send_messages_preserves_per_bubble_quote_end_to_end(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client, "_multi_message_delay_seconds", lambda *a, **kw: 0)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "group_quoted_burst"
    history = [
        {
            "role": "user",
            "content": "[Message: 😀 важные слова здесь]",
            "sid": 1,
            "mid": 42,
            "telegram_messages": [
                {"mid": 41, "text": "😀 важные слова здесь"},
                {"mid": 42, "text": "дописка"},
            ],
        },
        {
            "role": "user",
            "content": "[Message: второй вопрос]",
            "sid": 2,
            "mid": 10,
            "telegram_messages": [{"mid": 10, "text": "второй вопрос"}],
        },
    ]
    state.histories[key] = history
    batch = [
        {"text": "Точно подмечено.", "reply_to": 1, "quote": "важные слова"},
        {"text": "А тут без цитаты", "reply_to": 2},
    ]
    posts = []
    monkeypatch.setattr(
        llm_client.httpx,
        "AsyncClient",
        _sequenced_client(
            posts,
            [
                _tool_call_response(
                    "send_messages", json.dumps({"messages": batch}, ensure_ascii=False)
                )
            ],
        ),
    )
    update = _Update()
    update.effective_chat.type = "supergroup"
    bot = _AddressedBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert [m["text"] for m in bot.messages] == ["Точно подмечено", "А тут без цитаты"]
    assert "reply_to_message_id" not in bot.messages[0]
    rp = bot.messages[0]["reply_parameters"]
    assert rp.message_id == 41
    assert rp.quote == "важные слова"
    assert rp.quote_position == 3
    assert rp.allow_sending_without_reply is True
    assert "reply_parameters" not in bot.messages[1]
    assert bot.messages[1]["reply_to_message_id"] == 10
    assert history[-1]["telegram_messages"] == [
        {"text": "Точно подмечено", "mid": 701, "reply_mid": 41, "reply_sid": 1},
        {"text": "А тут без цитаты", "mid": 702, "reply_mid": 10, "reply_sid": 2},
    ]


@pytest.mark.parametrize(
    ("mentioned", "expected_outcome"),
    [(False, TurnOutcome.SILENT), (True, TurnOutcome.FAILED)],
)
def test_rejected_duplicate_reaction_with_empty_reply_is_not_delivered(
    monkeypatch, isolated_db, mentioned, expected_outcome
):
    posts = []
    responses = [
        _tool_call_response("react_to_message", '{"emoji": "🔥", "id": 1}'),
        _Response(200, {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ""}}],
            "usage": {},
        }),
    ]
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses),
    )
    key = f"group_dup_react_{mentioned}"
    history = [
        {"role": "user", "content": "[Message: шутка]", "sid": 1, "mid": 10},
        {
            "role": "assistant",
            "content": "",
            "reactions": [{"emoji": "🤡", "on_mid": 10, "on_sid": 1, "on": "шутка"}],
        },
    ]
    state.histories[key] = history
    bot = _ReactingBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, mentioned,
    ))

    assert outcome is expected_outcome
    assert bot.reactions == []
    assert bot.messages == []
    assert len(history) == 2


def test_rejected_duplicate_reaction_with_empty_terminal_reply_is_not_delivered(
    monkeypatch, isolated_db
):
    posts = []
    responses = [
        _tool_call_response("react_to_message", '{"emoji": "🔥", "id": 1}'),
        _tool_call_response("reply_to_message", '{"id": 1, "text": ""}'),
    ]
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses),
    )
    key = "group_dup_react_empty_reply"
    history = [
        {"role": "user", "content": "[Message: шутка]", "sid": 1, "mid": 10},
        {
            "role": "assistant",
            "content": "",
            "reactions": [{"emoji": "🤡", "on_mid": 10, "on_sid": 1, "on": "шутка"}],
        },
    ]
    state.histories[key] = history
    bot = _ReactingBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, False,
    ))

    assert outcome is TurnOutcome.SILENT
    assert bot.reactions == []
    assert len(history) == 2


def test_dm_streaming_syncs_status_text_and_handles_message_not_modified(
    monkeypatch, isolated_db
):
    from berangaria.tools import dispatch as tool_handlers

    class _StrictStatusMessage:
        message_id = 505

        def __init__(self, initial_text: str):
            self.text = initial_text
            self.edits = []
            self.deleted = False

        async def edit_text(self, text, **kwargs):
            if text == self.text:
                raise BadRequest("Message is not modified")
            self.text = text
            self.edits.append(text)

        async def delete(self):
            self.deleted = True

    class _StatusUpdate(_Update):
        def __init__(self):
            super().__init__()
            self.status_messages = []

            async def _reply_text(text, **kwargs):
                msg = _StrictStatusMessage(text)
                self.status_messages.append(msg)
                return msg

            self.message.reply_text = _reply_text

    round_num = 0

    async def fake_stream(client, url, *, payload, headers, on_content):
        nonlocal round_num
        round_num += 1
        if round_num == 1:
            return StreamedCompletionResponse(
                status_code=200,
                data={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_s1",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "раз"}'},
                            }],
                        },
                    }],
                    "usage": {},
                },
            )
        if round_num == 2:
            await on_content("Проверяю ещё детали")
            return StreamedCompletionResponse(
                status_code=200,
                data={
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "Проверяю ещё детали",
                            "tool_calls": [{
                                "id": "call_s2",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "два"}'},
                            }],
                        },
                    }],
                    "usage": {},
                },
            )
        await on_content("Готовый ответ")
        return StreamedCompletionResponse(
            status_code=200,
            data={
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Готовый ответ"},
                }],
                "usage": {},
            },
        )

    monkeypatch.setattr(
        tool_handlers,
        "web_search",
        lambda query, max_results=5, timelimit=None, region="ru-ru": "1. факт",
    )
    monkeypatch.setattr(llm_client, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", True)
    monkeypatch.setattr(llm_client, "STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(llm_client, "STREAM_PREVIEW_MIN_CHARS", 1)
    monkeypatch.setattr(memory_store, "memory", None)
    key = "private_status_sync"
    history = [{"role": "user", "content": "[Message: найди]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    update = _StatusUpdate()
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(update.status_messages) == 1
    status = update.status_messages[0]
    assert status.edits == [
        "Проверяю ещё детали",
        "🔍 Секунду...",
        "Готовый ответ",
    ]
    assert status.deleted is False
    assert bot.messages == []
    assert history[-1]["mid"] == 505


def test_plain_send_messages_and_auto_bubbles_persist_all_bubble_mids(
    monkeypatch, isolated_db
):
    posts = []
    responses = [
        _tool_call_response("send_messages", '{"messages": ["Первый бабл", "Второй бабл"]}'),
        _Response(200, {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Авто первый бабл.\n\nАвто второй бабл.",
                },
            }],
            "usage": {},
        }),
    ]
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client, "_multi_message_delay_seconds", lambda *a, **kw: 0)
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        llm_client.httpx, "AsyncClient", _sequenced_client(posts, responses),
    )
    key = "private_multi_mids"
    history = [{"role": "user", "content": "[Message: раз]", "sid": 1, "mid": 10}]
    state.histories[key] = history
    bot = _AddressedBot()

    first = asyncio.run(llm_client.send_llm_request(
        _Update(), _Context(bot), key, history, "Миша", 1, True,
    ))
    assert first is TurnOutcome.DELIVERED
    assert history[-1]["mid"] == 701
    assert history[-1]["telegram_messages"] == [
        {"text": "Первый бабл", "mid": 701, "reply_mid": 10, "reply_sid": 1},
        {"text": "Второй бабл", "mid": 702, "reply_mid": None, "reply_sid": None},
    ]

    history.append({"role": "user", "content": "[Message: два]", "sid": 2, "mid": 11})
    second_update = _Update()
    second_update.message.message_id = 11
    second = asyncio.run(llm_client.send_llm_request(
        second_update, _Context(bot), key, history, "Миша", 1, True,
    ))
    assert second is TurnOutcome.DELIVERED
    assert history[-1]["mid"] == 703
    assert history[-1]["telegram_messages"] == [
        {"text": "Авто первый бабл", "mid": 703, "reply_mid": 11, "reply_sid": 2},
        {"text": "Авто второй бабл", "mid": 704, "reply_mid": None, "reply_sid": None},
    ]


def test_chat_turn_reuses_pooled_http_client_with_per_request_timeout(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(llm_client, "STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(llm_client, "STREAM_PREVIEW_MIN_CHARS", 1)

    async def _run():
        await http_pool.close_all_async_clients()
        try:
            pooled = http_pool.get_async_client("chat")
            recorded_timeouts: list[dict | None] = []
            call_num = 0

            def handler(request: httpx.Request) -> httpx.Response:
                nonlocal call_num
                call_num += 1
                recorded_timeouts.append(request.extensions.get("timeout"))
                if call_num == 1:
                    return httpx.Response(
                        200,
                        json={
                            "choices": [{
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Первый ответ"},
                            }],
                            "usage": {},
                        },
                    )
                sse_body = (
                    'data: {"choices":[{"delta":{"role":"assistant","content":"Второй ответ"},'
                    '"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                ).encode()
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse_body,
                )

            pooled._mounts.clear()
            pooled._transport = httpx.MockTransport(handler)

            key = "private_pool_reuse"
            history = [{"role": "user", "content": "[Message: привет]", "sid": 1, "mid": 10}]
            state.histories[key] = history
            bot = _SuccessfulBot()

            monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
            first = await llm_client.send_llm_request(
                _Update(), _Context(bot), key, history, "Миша", 1, True,
            )
            assert first is TurnOutcome.DELIVERED
            assert http_pool.get_async_client("chat") is pooled
            assert pooled.is_closed is False

            history.append({"role": "user", "content": "[Message: ещё]", "sid": 2, "mid": 11})
            monkeypatch.setattr(llm_client, "STREAMING_ENABLED", True)
            second_update = _Update()
            second_update.message.message_id = 11
            second = await llm_client.send_llm_request(
                second_update, _Context(bot), key, history, "Миша", 1, True,
            )
            assert second is TurnOutcome.DELIVERED
            assert http_pool.get_async_client("chat") is pooled
            assert pooled.is_closed is False
            assert pooled.timeout == http_pool.DEFAULT_TIMEOUT

            assert len(recorded_timeouts) == 2
            for timeout_ext in recorded_timeouts:
                assert timeout_ext is not None
                assert timeout_ext["connect"] == pytest.approx(10.0)
                assert timeout_ext["read"] == pytest.approx(600.0)
                assert timeout_ext["write"] == pytest.approx(30.0)
                assert timeout_ext["pool"] == pytest.approx(10.0)
            assert [m["text"] for m in bot.messages] == ["Первый ответ", "Второй ответ"]
        finally:
            await http_pool.close_all_async_clients()

    asyncio.run(_run())


def test_auto_summarization_forwards_key_and_records_summary_analytics(
    monkeypatch, isolated_db
):
    captured_calls: list[dict] = []
    real_summarize = summarization.summarize_history

    async def spy_summarize(history, *, session_id=None, key=None):
        captured_calls.append({"session_id": session_id, "key": key})
        return await real_summarize(history, session_id=session_id, key=key)

    dummy_request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    summary_response = httpx.Response(200, request=dummy_request, json={
        "provider": "deepseek",
        "model": "deepseek-flash",
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Краткое резюме старого обсуждения"},
        }],
        "usage": {
            "prompt_tokens": 1000,
            "prompt_cache_hit_tokens": 200,
            "completion_tokens": 100,
            "total_tokens": 1100,
        },
    })
    chat_response = httpx.Response(200, request=dummy_request, json={
        "provider": "deepseek",
        "model": "deepseek-flash",
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Отвечаю после сжатия"},
        }],
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 20,
            "total_tokens": 220,
        },
    })

    posts = []
    monkeypatch.setattr(summarization, "summarize_history", spy_summarize)
    monkeypatch.setattr(summarization, "SUMMARY_INTERVAL", 2)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _sequenced_client(posts, [summary_response, chat_response]),
    )
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client, "MAX_CONTEXT_TOKENS", 1000)
    monkeypatch.setattr(memory_store, "memory", None)

    key = "group_-555"
    history = [
        {"role": "user", "content": "[Message: старое 1]", "sid": 1, "mid": 1},
        {"role": "assistant", "content": "ответ 1", "mid": 2},
        {"role": "user", "content": "[Message: свежее 1]", "sid": 2, "mid": 3},
        {"role": "user", "content": "[Message: свежее 2]", "sid": 3, "mid": 4},
    ]
    state.histories[key] = history
    state.chat_tokens[key] = 900  # > 85% of 1000 triggers auto-summarization

    update = _Update()
    update.effective_chat.id = -555
    update.effective_chat.type = "supergroup"
    bot = _SuccessfulBot()

    outcome = asyncio.run(llm_client.send_llm_request(
        update, _Context(bot), key, history, "Миша", 1, True,
    ))

    assert outcome is TurnOutcome.DELIVERED
    assert len(captured_calls) == 1
    assert captured_calls[0]["key"] == key
    assert captured_calls[0]["session_id"] == llm_client._chat_session_id(key)

    overview = analytics_store.get_overview("all", chat_id=-555)
    assert overview["summary_calls"] == 1
    assert overview["summary_cost_microusd"] > 0
    top_chats = analytics_store.get_top_chats(period="all")
    assert any(
        row["chat_id"] == -555 and row["summary_calls"] == 1 and row["chat_calls"] == 1
        for row in top_chats
    )
