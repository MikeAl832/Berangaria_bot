import asyncio
from types import SimpleNamespace

from berangaria.chat import handlers


class _Message:
    def __init__(self):
        self.replies = []

    async def reply_text(self, text, **kwargs):
        self.replies.append((text, kwargs))


def _message_update(*, user_id: int, chat_id: int, chat_type: str):
    return SimpleNamespace(
        message=_Message(),
        effective_user=SimpleNamespace(id=user_id, first_name="User"),
        effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
    )


def test_top_uses_same_group_allowlist_as_stats(monkeypatch):
    update = _message_update(user_id=999, chat_id=-100, chat_type="supergroup")
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(handlers.analytics_ui, "render_top", lambda chat_id: f"top:{chat_id}")

    asyncio.run(handlers.top(update, SimpleNamespace()))

    assert update.message.replies == [("top:-100", {})]


def test_dashboard_is_owner_only_and_private(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 42)
    monkeypatch.setattr(
        handlers.analytics_ui,
        "render_dashboard",
        lambda *args: ("dashboard", "keyboard"),
    )

    stranger = _message_update(user_id=7, chat_id=7, chat_type="private")
    asyncio.run(handlers.dashboard(stranger, SimpleNamespace()))
    assert stranger.message.replies == []

    group_owner = _message_update(user_id=42, chat_id=-100, chat_type="supergroup")
    asyncio.run(handlers.dashboard(group_owner, SimpleNamespace()))
    assert "только в личном чате" in group_owner.message.replies[0][0]

    owner = _message_update(user_id=42, chat_id=42, chat_type="private")
    asyncio.run(handlers.dashboard(owner, SimpleNamespace()))
    assert owner.message.replies == [("dashboard", {"reply_markup": "keyboard"})]


class _Callback:
    def __init__(self, user_id: int):
        self.from_user = SimpleNamespace(id=user_id)
        self.message = SimpleNamespace(chat=SimpleNamespace(type="private"))
        self.data = "dashboard:leaders:30d"
        self.answers = []
        self.edits = []

    async def answer(self, text=None, **kwargs):
        self.answers.append((text, kwargs))

    async def edit_message_text(self, **kwargs):
        self.edits.append(kwargs)


def test_dashboard_callback_rechecks_owner(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 42)
    monkeypatch.setattr(
        handlers.analytics_ui,
        "render_dashboard",
        lambda page, period: (f"{page}:{period}", "keyboard"),
    )

    foreign_query = _Callback(7)
    asyncio.run(
        handlers.dashboard_callback(
            SimpleNamespace(callback_query=foreign_query), SimpleNamespace()
        )
    )
    assert foreign_query.edits == []
    assert foreign_query.answers == [("Недоступно", {"show_alert": True})]

    owner_query = _Callback(42)
    asyncio.run(
        handlers.dashboard_callback(
            SimpleNamespace(callback_query=owner_query), SimpleNamespace()
        )
    )
    assert owner_query.edits == [
        {"text": "leaders:30d", "reply_markup": "keyboard"}
    ]



def test_ping_replies_with_pong_and_update_facts(monkeypatch):
    update = _message_update(user_id=7, chat_id=-100, chat_type="supergroup")
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(
        handlers.polling_diagnostics,
        "snapshot",
        lambda: SimpleNamespace(
            hostname="bot-host",
            pid=4242,
            uptime_seconds=125.4,
            seconds_since_update=3.2,
            updates_seen=17,
        ),
    )

    asyncio.run(handlers.ping(update, SimpleNamespace()))

    assert len(update.message.replies) == 1
    text = update.message.replies[0][0]
    assert text.startswith("pong\n")
    assert "uptime=125s" in text
    assert "since_update=3s" in text
    assert "updates=17" in text
    assert "pid=4242" in text


def test_ping_uses_same_group_allowlist_as_stats(monkeypatch):
    update = _message_update(user_id=999, chat_id=-100, chat_type="supergroup")
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-200])

    asyncio.run(handlers.ping(update, SimpleNamespace()))

    assert update.message.replies == []


def test_format_ping_reply_handles_never_updated(monkeypatch):
    monkeypatch.setattr(
        handlers.polling_diagnostics,
        "snapshot",
        lambda: SimpleNamespace(
            hostname="h",
            pid=1,
            uptime_seconds=None,
            seconds_since_update=None,
            updates_seen=0,
        ),
    )
    text = handlers._format_ping_reply()
    assert text == "pong\nuptime=n/a since_update=never updates=0 pid=1"


def test_dashboard_errors_keeps_up_to_120_chars_and_normalizes_whitespace(monkeypatch):
    from berangaria.chat import analytics_ui

    long_cause = (
        "chat=-1001234567890:   Upstream timeout\n"
        "while connecting to <api> & retry exhausted after 5 attempts"
    )
    over_limit = "prefix " + ("x" * 150)
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_recent_alerts",
        lambda period, limit=8: [
            {
                "occurred_at": 1_800_000_000.0,
                "category": "LLM",
                "message": long_cause,
                "count": 2,
            },
            {
                "occurred_at": 1_800_000_060.0,
                "category": "DB",
                "message": over_limit,
                "count": 1,
            },
            {
                "occurred_at": 1_800_000_120.0,
                "category": "Misc",
                "message": "   \n  ",
                "count": 1,
            },
        ],
    )

    text, _ = analytics_ui.render_dashboard("errors", "7d")

    expected_normalized = (
        "chat=-1001234567890: Upstream timeout "
        "while connecting to <api> & retry exhausted after 5 attempts"
    )
    assert len(expected_normalized) > 40
    assert f"  {expected_normalized}" in text
    assert "&lt;" not in text
    assert "&amp;" not in text
    assert f"  {over_limit[:120]}\n" in text
    assert "x" * 121 not in text
    assert "  (без описания)" in text
    assert "Без имени" not in text


def test_render_dashboard_queries_tracking_started_only_for_overview(monkeypatch):
    from berangaria.chat import analytics_ui

    tracking_calls = []
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_tracking_started_at",
        lambda: tracking_calls.append(1) or 1_800_000_000.0,
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_overview",
        lambda period: {
            "prompt_tokens": 100,
            "cached_tokens": 50,
            "cost_microusd": 1000,
            "requests": 2,
            "total_tokens": 120,
            "messages": 5,
            "active_users": 2,
            "assistant_replies": 2,
            "bot_reactions": 1,
            "incoming_reactions": 0,
        },
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_leaderboards",
        lambda period, limit=5: {
            "messages": [],
            "cost": [],
            "replies": [],
            "bot_reactions": [],
        },
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_activity",
        lambda period: {"hours": [], "weekdays": []},
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_recent_alerts",
        lambda period, limit=8: [],
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_top_chats",
        lambda since=None, limit=8: [],
    )

    for page in ("chats", "leaders", "activity", "errors", "system"):
        text, _ = analytics_ui.render_dashboard(page, "7d")
        assert "Собирается с " not in text
    assert tracking_calls == []

    overview_text, _ = analytics_ui.render_dashboard("overview", "7d")
    assert "Собирается с " in overview_text
    assert tracking_calls == [1]


def test_overview_surfaces_summary_cost_only_when_nonzero(monkeypatch):
    from berangaria.chat import analytics_ui

    base_overview = {
        "prompt_tokens": 1000,
        "cached_tokens": 800,
        "cost_microusd": 5000,
        "requests": 5,
        "total_tokens": 1200,
        "messages": 10,
        "active_users": 3,
        "assistant_replies": 4,
        "bot_reactions": 1,
        "incoming_reactions": 2,
        "summary_calls": 0,
        "summary_cost_microusd": 0,
        "summary_cost_usd": 0.0,
    }
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_tracking_started_at",
        lambda: None,
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_overview",
        lambda period: dict(base_overview),
    )

    without_summary, _ = analytics_ui.render_dashboard("overview", "7d")
    assert "суммаризация" not in without_summary

    with_summary_data = dict(
        base_overview,
        summary_calls=3,
        summary_cost_microusd=450,
        summary_cost_usd=0.00045,
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_overview",
        lambda period: with_summary_data,
    )

    with_summary, _ = analytics_ui.render_dashboard("overview", "7d")
    assert "в т.ч. суммаризация: $0.000450 (3)" in with_summary


def test_chats_tab_renders_per_chat_breakdown_and_mobile_keyboard(monkeypatch):
    from berangaria.chat import analytics_ui

    assert analytics_ui.parse_dashboard_callback("dashboard:chats:30d") == (
        "chats",
        "30d",
    )
    monkeypatch.setattr(
        analytics_ui.analytics_store,
        "get_top_chats",
        lambda since=None, limit=8: [
            {
                "chat_id": -100123,
                "chat_type": "supergroup",
                "user_name": "",
                "calls": 18,
                "chat_calls": 15,
                "summary_calls": 3,
                "total_tokens": 142_000,
                "cost_microusd": 41_200,
                "cost_usd": 0.0412,
                "cache_hit_rate": 0.78,
            },
            {
                "chat_id": 42,
                "chat_type": "private",
                "user_name": "Аня",
                "calls": 5,
                "chat_calls": 5,
                "summary_calls": 0,
                "total_tokens": 8_000,
                "cost_microusd": 1_200,
                "cost_usd": 0.0012,
                "cache_hit_rate": 0.9,
            },
        ],
    )

    text, keyboard = analytics_ui.render_dashboard("chats", "7d")

    assert "Расходы по чатам · 7 дней" in text
    assert "1. Группа -100123 — $0.0412" in text
    assert "18 вызов. (чат 15 / сумм. 3) · 142 000 ток. · кэш 78%" in text
    assert "2. ЛС · Аня (42) — $0.001200" in text
    assert "5 вызов. · 8 000 ток. · кэш 90%" in text
    # 3 rows: periods (4) + 3 tabs + 3 tabs.
    assert [len(row) for row in keyboard.inline_keyboard] == [4, 3, 3]


def test_render_health_report_healthy_and_degraded_and_empty():
    from datetime import UTC, datetime

    from berangaria.chat import analytics_ui

    healthy = {
        "polling": {
            "uptime_seconds": 3 * 3600 + 12 * 60,
            "seconds_since_poll": 4.2,
            "polls_seen": 1140,
            "seconds_since_update": 135.0,
            "heartbeat_age_seconds": 80.0,
            "last_error_type": None,
        },
        "llm": {
            "provider": "deepseek",
            "model": "deepseek-flash",
            "cache_hit_rate_24h": 0.84,
        },
        "memory": {
            "mem0_initialized": True,
            "qdrant_status": "ok",
            "qdrant_latency_ms": 18.4,
            "sticker_count": 315,
            "sticker_applied_version": 3,
            "sticker_target_version": 3,
            "mem0_facts_count": 42,
            "sqlite_facts_count": 42,
            "queue": {
                "waiting": 0,
                "pending": 1,
                "processing": 0,
                "dead": 0,
                "needs_reconcile": 0,
            },
        },
        "caches": {
            "histories": 6,
            "media_image_cache": 12,
            "media_image_cache_max": 500,
            "media_description_cache": 40,
            "media_description_cache_max": 500,
            "message_buffer": 0,
            "album_buffer": 0,
        },
        "storage": {
            "db_size_bytes": 4_404_019,
            "log_size_bytes": 1_887_436,
        },
        "summary": {
            "next_run_at": datetime(2026, 6, 15, 11, 0, tzinfo=UTC),
            "next_run_in_seconds": 2 * 3600 + 15 * 60,
        },
    }
    report = analytics_ui.render_health_report(healthy)
    assert "Polling: 🟢 OK" in report
    assert "аптайм: 3ч 12м · опросов: 1 140" in report
    assert "последний poll: 4с · апдейт: 2м 15с" in report
    assert "heartbeat: 1м 20с · ошибок: нет" in report
    assert "Модель: deepseek-flash (deepseek)" in report
    assert "кэш prompt (24ч): 84%" in report
    assert "Mem0: 🟢 готов · Qdrant: 🟢 ok (18 мс)" in report
    assert "факты: Mem0 42 / SQLite 42 (совпадают)" in report
    assert "стикеры: 315 · индекс v3/v3 (🟢)" in report
    assert "очередь: wait 0 / pend 1 / proc 0 / dead 0 / rec 0" in report
    assert "истории: 6 · фото: 12/500 · описания: 40/500 · буферы: 0" in report
    assert "БД: 4.2 МБ · лог: 1.8 МБ" in report
    assert "через 2ч 15м" in report

    degraded = {
        "polling": {
            "uptime_seconds": 5 * 3600,
            "seconds_since_poll": 965.0,
            "polls_seen": 890,
            "seconds_since_update": None,
            "heartbeat_age_seconds": 750.0,
            "last_error_type": "TimedOut",
            "last_error_age_seconds": 45.0,
        },
        "llm": {"provider": "openrouter", "model": "deepseek-flash", "cache_hit_rate_24h": None},
        "memory": {
            "mem0_initialized": False,
            "qdrant_status": "timeout",
            "qdrant_latency_ms": 3000.0,
            "sticker_count": 315,
            "sticker_applied_version": 2,
            "sticker_target_version": 3,
            "mem0_facts_count": 40,
            "sqlite_facts_count": 42,
            "queue": {
                "waiting": 1,
                "pending": 4,
                "processing": 0,
                "dead": 2,
                "needs_reconcile": 1,
            },
        },
        "caches": {
            "histories": 2,
            "media_image_cache": 3,
            "media_image_cache_max": 500,
            "media_description_cache": 5,
            "media_description_cache_max": 500,
            "message_buffer": 1,
            "album_buffer": 1,
        },
        "storage": {"db_size_bytes": 512, "log_size_bytes": None},
        "summary": {"next_run_at": "05:00", "next_run_in_seconds": None},
    }
    degraded_report = analytics_ui.render_health_report(degraded)
    assert "Polling: 🟡 задержка" in degraded_report
    assert "ошибка: TimedOut (45с)" in degraded_report
    assert "кэш prompt (24ч): н/д" in degraded_report
    assert "Mem0: 🔴 не готов · Qdrant: 🔴 timeout (3000 мс)" in degraded_report
    assert "⚠️ рассинхрон" in degraded_report
    assert "v2/v3 (⚠️ устарел)" in degraded_report
    assert "wait 1 / pend 4 / proc 0 / dead 2 / rec 1 ⚠️" in degraded_report
    assert "буферы: 2 (msg 1, alb 1)" in degraded_report
    assert "БД: 512 Б · лог: н/д" in degraded_report

    # Empty dict and severe stall/error must render safely without raising.
    empty_report = analytics_ui.render_health_report({})
    assert "Состояние системы" in empty_report

    severe_report = analytics_ui.render_health_report(
        {
            "polling": {"uptime_seconds": 7200, "seconds_since_poll": 2400},
            "llm": {"cache_hit_rate_24h": float("nan")},
            "memory": {"qdrant_status": "error"},
        }
    )
    assert "Polling: 🔴 застрял" in severe_report
    assert "кэш prompt (24ч): н/д" in severe_report
    assert "Qdrant: 🔴 error" in severe_report


def test_dashboard_system_tab_has_refresh_button_and_optional_health():
    from berangaria.chat import analytics_ui

    assert analytics_ui.parse_dashboard_callback("dashboard:system:30d") == (
        "system",
        "30d",
    )

    fallback_text, fallback_kb = analytics_ui.render_dashboard("system", "30d")
    assert "пока недоступны" in fallback_text
    assert fallback_kb.inline_keyboard[0][0].text == "🔄 Обновить"
    assert fallback_kb.inline_keyboard[0][0].callback_data == "dashboard:system:30d"

    live_text, live_kb = analytics_ui.render_dashboard(
        "system",
        "7d",
        health={"llm": {"provider": "deepseek", "model": "deepseek-flash"}},
    )
    assert "deepseek-flash (deepseek)" in live_text
    assert live_kb.inline_keyboard[0][0].callback_data == "dashboard:system:7d"


def test_health_command_is_owner_private_and_renders_snapshot(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 42)
    collected_args = []

    async def fake_collect(*, next_summary_run=None):
        collected_args.append(next_summary_run)
        return {"llm": {"provider": "deepseek", "model": "deepseek-flash"}}

    monkeypatch.setattr(handlers.health, "collect_health_snapshot", fake_collect)
    monkeypatch.setattr(
        handlers.analytics_ui,
        "render_health_report",
        lambda snapshot: f"health:{snapshot['llm']['model']}",
    )

    stranger = _message_update(user_id=7, chat_id=7, chat_type="private")
    asyncio.run(handlers.health_command(stranger, SimpleNamespace()))
    assert stranger.message.replies == []
    assert collected_args == []

    group_owner = _message_update(user_id=42, chat_id=-100, chat_type="supergroup")
    asyncio.run(handlers.health_command(group_owner, SimpleNamespace()))
    assert "только в личном чате" in group_owner.message.replies[0][0]
    assert collected_args == []

    owner = _message_update(user_id=42, chat_id=42, chat_type="private")
    asyncio.run(handlers.health_command(owner, SimpleNamespace()))
    assert owner.message.replies == [("health:deepseek-flash", {})]
    assert collected_args == [handlers.next_summary_run]


def test_dashboard_callback_supports_chats_and_system_tabs(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 42)
    health_calls = []

    async def fake_collect(*, next_summary_run=None):
        health_calls.append(next_summary_run)
        return {"llm": {"provider": "deepseek", "model": "deepseek-flash"}}

    render_calls = []

    def fake_render(page, period, **kwargs):
        render_calls.append((page, period, kwargs))
        return f"{page}:{period}:{bool(kwargs.get('health'))}", "kb"

    monkeypatch.setattr(handlers.health, "collect_health_snapshot", fake_collect)
    monkeypatch.setattr(handlers.analytics_ui, "render_dashboard", fake_render)

    chats_q = _Callback(42)
    chats_q.data = "dashboard:chats:30d"
    asyncio.run(
        handlers.dashboard_callback(
            SimpleNamespace(callback_query=chats_q), SimpleNamespace()
        )
    )
    assert chats_q.edits == [{"text": "chats:30d:False", "reply_markup": "kb"}]
    assert health_calls == []

    system_q = _Callback(42)
    system_q.data = "dashboard:system:7d"
    asyncio.run(
        handlers.dashboard_callback(
            SimpleNamespace(callback_query=system_q), SimpleNamespace()
        )
    )
    assert system_q.edits == [{"text": "system:7d:True", "reply_markup": "kb"}]
    assert health_calls == [handlers.next_summary_run]
    assert render_calls[-1][2]["health"] == {
        "llm": {"provider": "deepseek", "model": "deepseek-flash"}
    }
