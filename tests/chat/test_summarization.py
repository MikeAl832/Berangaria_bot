import asyncio
import time

from berangaria import app as main
from berangaria.chat.summarization import scheduled_summary_status
from berangaria.core import state


def test_scheduled_summary_skips_short_history():
    assert scheduled_summary_status(
        19,
        last_activity=0.0,
        now=1_000.0,
        interval=10,
        min_extra=10,
        quiet_seconds=600,
    ) == "too_short"


def test_scheduled_summary_ready_when_enough_and_quiet():
    assert scheduled_summary_status(
        20,
        last_activity=100.0,
        now=800.0,
        interval=10,
        min_extra=10,
        quiet_seconds=600,
    ) == "ready"


def test_scheduled_summary_postpones_recent_activity():
    assert scheduled_summary_status(
        25,
        last_activity=700.0,
        now=800.0,
        interval=10,
        min_extra=10,
        quiet_seconds=600,
    ) == "recent"


def test_scheduled_summary_missing_activity_is_ready():
    assert scheduled_summary_status(
        20,
        last_activity=None,
        now=800.0,
        interval=10,
        min_extra=10,
        quiet_seconds=600,
    ) == "ready"


def test_scheduled_summary_quiet_zero_never_postpones():
    assert scheduled_summary_status(
        20,
        last_activity=799.0,
        now=800.0,
        interval=10,
        min_extra=10,
        quiet_seconds=0,
    ) == "ready"


def _history(n):
    return [
        {"role": "user", "content": f"[Message: m{i}]", "sid": i + 1, "mid": i + 10}
        for i in range(n)
    ]


def _patch_schedule(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "SUMMARY_INTERVAL", 10)
    monkeypatch.setattr(main, "SUMMARY_MIN_EXTRA", 10)
    monkeypatch.setattr(main, "SUMMARY_QUIET_SECONDS", 600)
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    state.histories.clear()
    state.last_activity.clear()


def test_scheduled_slot_skips_short_chat(monkeypatch, tmp_path):
    called = []

    async def fake_summarize(history, *, key=None):
        called.append(key)
        return history

    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("berangaria.chat.llm_client.summarize_history", fake_summarize)
    _patch_schedule(monkeypatch, tmp_path)
    key = "group_-1"
    state.histories[key] = _history(12)
    state.last_activity[key] = time.time() - 3_600

    count = asyncio.run(main.run_scheduled_summarization_slot(sleep=fake_sleep))

    assert count == 0
    assert called == []
    assert sleeps == []


def test_scheduled_slot_postpones_once_then_skips_if_still_active(
    monkeypatch, tmp_path
):
    called = []

    async def fake_summarize(history, *, key=None):
        called.append(key)
        return history

    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("berangaria.chat.llm_client.summarize_history", fake_summarize)
    _patch_schedule(monkeypatch, tmp_path)
    key = "group_-1"
    state.histories[key] = _history(25)
    state.last_activity[key] = time.time()

    count = asyncio.run(main.run_scheduled_summarization_slot(sleep=fake_sleep))

    assert count == 0
    assert called == []
    assert sleeps == [600]


def test_scheduled_slot_summarizes_after_quiet_postpone(monkeypatch, tmp_path):
    called = []

    async def fake_summarize(history, *, key=None):
        called.append(key)
        compressed = [{"role": "user", "content": "[Previous conversation summary: x]"}]
        compressed.extend(history[-10:])
        return compressed

    async def fake_sleep(seconds):
        state.last_activity["group_-1"] = time.time() - 3_600

    monkeypatch.setattr("berangaria.chat.llm_client.summarize_history", fake_summarize)
    _patch_schedule(monkeypatch, tmp_path)
    key = "group_-1"
    state.histories[key] = _history(25)
    state.last_activity[key] = time.time()

    count = asyncio.run(main.run_scheduled_summarization_slot(sleep=fake_sleep))

    assert count == 1
    assert called == [key]
    assert len(state.histories[key]) == 11


def test_scheduled_slot_summarizes_quiet_chat_without_sleep(monkeypatch, tmp_path):
    called = []

    async def fake_summarize(history, *, key=None):
        called.append(key)
        compressed = [{"role": "user", "content": "[Previous conversation summary: x]"}]
        compressed.extend(history[-10:])
        return compressed

    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("berangaria.chat.llm_client.summarize_history", fake_summarize)
    _patch_schedule(monkeypatch, tmp_path)
    key = "group_-1"
    state.histories[key] = _history(25)
    state.last_activity[key] = time.time() - 3_600

    count = asyncio.run(main.run_scheduled_summarization_slot(sleep=fake_sleep))

    assert count == 1
    assert called == [key]
    assert sleeps == []
    assert len(state.histories[key]) == 11


def test_summarize_command_resets_chat_tokens_on_success(monkeypatch, isolated_db):
    from types import SimpleNamespace

    from berangaria.chat import handlers

    key = "private_42"
    monkeypatch.setattr(handlers, "SUMMARY_INTERVAL", 10)
    monkeypatch.setattr(handlers, "ADMIN_MODE", False)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)

    state.histories[key] = _history(15)
    state.chat_tokens[key] = 30_000
    state.api_call_count[key] = 7

    async def fake_summarize(history, *, key=None):
        return [{"role": "user", "content": "[Previous conversation summary: ok]"}] + history[-10:]

    monkeypatch.setattr(handlers, "summarize_history", fake_summarize)

    edits = []

    class _StatusMsg:
        async def edit_text(self, text, **kwargs):
            edits.append(text)

    async def reply_text(text, **kwargs):
        return _StatusMsg()

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=42, type="private"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(reply_text=reply_text),
    )

    asyncio.run(handlers.summarize_command(update, SimpleNamespace()))

    assert len(state.histories[key]) == 11
    assert key not in state.chat_tokens
    assert state.api_call_count[key] == 7
    assert any("Диалог сжат" in text for text in edits)


def test_summarize_command_keeps_chat_tokens_when_summarization_fails(
    monkeypatch, isolated_db
):
    from types import SimpleNamespace

    from berangaria.chat import handlers

    key = "private_42"
    monkeypatch.setattr(handlers, "SUMMARY_INTERVAL", 10)
    monkeypatch.setattr(handlers, "ADMIN_MODE", False)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)

    state.histories[key] = _history(15)
    state.chat_tokens[key] = 30_000

    async def failing_summarize(history, *, key=None):
        return history

    monkeypatch.setattr(handlers, "summarize_history", failing_summarize)

    edits = []

    class _StatusMsg:
        async def edit_text(self, text, **kwargs):
            edits.append(text)

    async def reply_text(text, **kwargs):
        return _StatusMsg()

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=42, type="private"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(reply_text=reply_text),
    )

    asyncio.run(handlers.summarize_command(update, SimpleNamespace()))

    assert state.chat_tokens[key] == 30_000
    assert any("Не удалось создать резюме" in text for text in edits)


def test_clear_resets_chat_tokens_and_api_call_count(monkeypatch, isolated_db):
    from types import SimpleNamespace

    from berangaria.chat import handlers, ui_kit

    key = "private_42"
    monkeypatch.setattr(handlers, "ADMIN_MODE", False)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)

    state.histories[key] = _history(3)
    state.save_history(key)
    state.chat_tokens[key] = 28_500
    state.api_call_count[key] = 14

    replies = []

    async def reply_text(text, **kwargs):
        replies.append((text, kwargs))

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=42, type="private"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(reply_text=reply_text),
    )

    # Without args, /clear asks for inline confirmation without deleting yet.
    asyncio.run(handlers.clear(update, SimpleNamespace(args=[])))
    assert key in state.histories
    assert len(replies) == 1
    assert "Очистить историю диалога" in replies[0][0]
    assert replies[0][1]["parse_mode"] == ui_kit.HTML_SEND_KWARGS["parse_mode"]
    assert replies[0][1]["reply_markup"].inline_keyboard[0][0].callback_data == "clear:confirm:42"

    # With "force", /clear deletes immediately and resets counters.
    asyncio.run(handlers.clear(update, SimpleNamespace(args=["force"])))

    assert key not in state.histories
    assert key not in state.chat_tokens
    assert key not in state.api_call_count
    assert "История очищена" in replies[1][0]
    assert replies[1][1]["parse_mode"] == ui_kit.HTML_SEND_KWARGS["parse_mode"]


def test_clear_preserves_counters_when_db_delete_fails(monkeypatch):
    from types import SimpleNamespace

    from berangaria.chat import handlers

    key = "private_42"
    monkeypatch.setattr(handlers, "ADMIN_MODE", False)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(state, "delete_history", lambda _key: False)

    state.histories[key] = _history(3)
    state.chat_tokens[key] = 28_500
    state.api_call_count[key] = 14

    replies = []

    async def reply_text(text, **kwargs):
        replies.append(text)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=42, type="private"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(reply_text=reply_text),
    )

    asyncio.run(handlers.clear(update, SimpleNamespace(args=["force"])))

    assert key in state.histories
    assert state.chat_tokens[key] == 28_500
    assert state.api_call_count[key] == 14
    assert any("Не удалось очистить историю" in text for text in replies)


def test_parse_history_key_extracts_chat_id_and_type():
    from berangaria.chat import summarization

    assert summarization._parse_history_key("private_42") == (42, "private")
    assert summarization._parse_history_key("group_-1001234567890") == (
        -1001234567890,
        "group",
    )
    assert summarization._parse_history_key(None) == (0, "unknown")
    assert summarization._parse_history_key("group_bad") == (0, "unknown")


def test_summarize_history_records_deepseek_usage_and_cost(monkeypatch, isolated_db):
    from berangaria.analytics import store as analytics_store
    from berangaria.chat import summarization

    class _Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json, headers):
            return summarization.httpx.Response(
                200,
                json={
                    "model": "deepseek-flash",
                    "choices": [{"message": {"content": "Краткая сводка группы"}}],
                    "usage": {
                        "prompt_tokens": 10_000,
                        "prompt_cache_hit_tokens": 8_000,
                        "completion_tokens": 500,
                        "total_tokens": 10_500,
                    },
                },
                request=summarization.httpx.Request("POST", url),
            )

    monkeypatch.setattr(summarization.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(summarization, "SUMMARY_INTERVAL", 2)
    monkeypatch.setattr(summarization, "PRICE_PROMPT_CACHE_MISS", 1.0)
    monkeypatch.setattr(summarization, "PRICE_PROMPT_CACHE_HIT", 0.1)
    monkeypatch.setattr(summarization, "PRICE_PROMPT_CACHE_WRITE", 0.0)
    monkeypatch.setattr(summarization, "PRICE_COMPLETION", 2.0)

    history = _history(5)
    result = asyncio.run(
        summarization.summarize_history(history, key="group_-100555")
    )

    assert len(result) == 3
    overview = analytics_store.get_overview("all", chat_id=-100555)
    # Cost: 2000*1.0/1M + 8000*0.1/1M + 500*2.0/1M = 0.002 + 0.0008 + 0.001 = 0.0038
    assert overview["requests"] == 1
    assert overview["summary_calls"] == 1
    assert overview["cached_tokens"] == 8_000
    assert overview["total_tokens"] == 10_500
    assert overview["summary_cost_microusd"] == 3800
    assert overview["cost_microusd"] == 3800

    top_chats = analytics_store.get_top_chats()
    assert len(top_chats) == 1
    assert top_chats[0]["chat_id"] == -100555
    assert top_chats[0]["chat_type"] == "group"
    assert top_chats[0]["summary_calls"] == 1
    assert top_chats[0]["chat_calls"] == 0
    assert top_chats[0]["cache_hit_rate"] == 0.8


def test_summarize_history_records_openrouter_billed_cost_for_private_chat(
    monkeypatch, isolated_db
):
    from berangaria.analytics import store as analytics_store
    from berangaria.chat import summarization

    class _Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json, headers):
            return summarization.httpx.Response(
                200,
                json={
                    "provider": "OpenRouter",
                    "model": "deepseek/deepseek-flash",
                    "choices": [{"message": {"content": "Личная сводка"}}],
                    "usage": {
                        "prompt_tokens": 4_000,
                        "prompt_tokens_details": {
                            "cached_tokens": 2_000,
                            "cache_write_tokens": 500,
                        },
                        "completion_tokens": 400,
                        "total_tokens": 4_400,
                        "cost": "0.0025",
                    },
                },
                request=summarization.httpx.Request("POST", url),
            )

    monkeypatch.setattr(summarization.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(summarization, "SUMMARY_INTERVAL", 2)

    result = asyncio.run(
        summarization.summarize_history(_history(4), key="private_42")
    )

    assert len(result) == 3
    overview = analytics_store.get_overview("all", chat_id=42)
    assert overview["summary_calls"] == 1
    assert overview["cached_tokens"] == 2_000
    assert overview["summary_cost_microusd"] == 2500


def test_summarize_history_is_unaffected_when_analytics_store_raises(
    monkeypatch, caplog
):
    from berangaria.chat import summarization

    class _Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json, headers):
            return summarization.httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Сводка несмотря на сбой БД"}}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 100,
                        "total_tokens": 1100,
                    },
                },
                request=summarization.httpx.Request("POST", url),
            )

    def _boom(**kwargs):
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr(summarization.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(summarization, "SUMMARY_INTERVAL", 2)
    monkeypatch.setattr(summarization.analytics_store, "record_llm_usage", _boom)

    history = _history(4)
    with caplog.at_level("WARNING"):
        result = asyncio.run(
            summarization.summarize_history(history, key="group_-100")
        )

    assert result is not history
    assert len(result) == 3
    assert "Сводка несмотря на сбой БД" in result[0]["content"]
    assert "не удалось записать usage суммаризации" in caplog.text
