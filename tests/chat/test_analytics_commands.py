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

    for page in ("leaders", "activity", "errors"):
        text, _ = analytics_ui.render_dashboard(page, "7d")
        assert "Собирается с " not in text
    assert tracking_calls == []

    overview_text, _ = analytics_ui.render_dashboard("overview", "7d")
    assert "Собирается с " in overview_text
    assert tracking_calls == [1]
