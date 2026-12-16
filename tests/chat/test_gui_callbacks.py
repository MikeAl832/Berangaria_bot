"""Comprehensive tests for interactive HTML commands and inline callback handlers."""

from __future__ import annotations

import asyncio
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest
from telegram.constants import KeyboardButtonStyle, ParseMode
from telegram.error import BadRequest

from berangaria.chat import handlers
from berangaria.core import state

_TELEGRAM_ALLOWED_TAGS = {"b", "i", "code", "pre", "blockquote", "a"}


class _HTMLValidator(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in _TELEGRAM_ALLOWED_TAGS, f"Unexpected HTML tag: <{tag}>"
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack.pop() == tag


def _assert_valid_html(text: str) -> None:
    parser = _HTMLValidator()
    parser.feed(text)
    parser.close()
    assert parser.stack == []


def _assert_html_kwargs(kwargs: dict) -> None:
    assert kwargs["parse_mode"] == ParseMode.HTML
    assert kwargs["link_preview_options"].is_disabled is True


@pytest.fixture(autouse=True)
def _reset_gui_state():
    state.reset_runtime_settings()
    handlers.reset_knock_throttle()
    yield
    state.reset_runtime_settings()
    handlers.reset_knock_throttle()


class _FakeMessage:
    def __init__(self, chat, *, text: str = ""):
        self.chat = chat
        self.text = text
        self.caption = None
        self.message_id = 100
        self.replies: list[tuple[str, dict]] = []
        self.status_edits: list[tuple[str, dict]] = []

    async def reply_text(self, text: str, **kwargs):
        self.replies.append((text, kwargs))
        parent = self

        class _SentMsg:
            async def edit_text(self, new_text: str, **edit_kwargs):
                parent.status_edits.append((new_text, edit_kwargs))

        return _SentMsg()


class _FakeQuery:
    def __init__(
        self,
        *,
        user_id: int,
        data: str,
        chat_id: int = 1,
        chat_type: str = "private",
        is_bot: bool = False,
        message_text: str = "",
        edit_error: Exception | None = None,
    ):
        self.from_user = SimpleNamespace(id=user_id, first_name="User", is_bot=is_bot)
        self.message = SimpleNamespace(
            chat=SimpleNamespace(id=chat_id, type=chat_type),
            text=message_text,
        )
        self.data = data
        self.answers: list[tuple[str | None, dict]] = []
        self.edits: list[dict] = []
        self._edit_error = edit_error

    async def answer(self, text: str | None = None, **kwargs):
        self.answers.append((text, kwargs))

    async def edit_message_text(self, **kwargs):
        if self._edit_error is not None:
            raise self._edit_error
        self.edits.append(kwargs)


def _make_admin_context(*, admin_ids: set[int] = frozenset(), args=None, bot_name="Бер"):
    async def get_chat_member(chat_id: int, user_id: int):
        status = "administrator" if user_id in admin_ids else "member"
        return SimpleNamespace(status=status)

    return SimpleNamespace(
        args=list(args) if args is not None else [],
        bot=SimpleNamespace(
            id=999,
            username="ber_bot",
            first_name=bot_name,
            get_chat_member=get_chat_member,
        ),
    )


def _msg_update(user_id: int, chat_id: int, chat_type: str, *, text: str = ""):
    chat = SimpleNamespace(id=chat_id, type=chat_type, title="Чат")
    return SimpleNamespace(
        message=_FakeMessage(chat, text=text),
        effective_chat=chat,
        effective_user=SimpleNamespace(id=user_id, first_name="Пользователь", is_bot=False),
    )


def _history(n: int) -> list[dict]:
    return [
        {"role": "user", "content": f"[Message: msg-{i}]", "sid": i + 1, "mid": i + 10}
        for i in range(n)
    ]


# ========== /start ==========


def test_start_renders_scoped_html_cards_and_keyboards(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1, 2])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    # Group /start
    grp = _msg_update(user_id=2, chat_id=-100, chat_type="supergroup")
    asyncio.run(handlers.start(grp, _make_admin_context(bot_name="Бер <v5>")))
    grp_text, grp_kw = grp.message.replies[0]
    _assert_valid_html(grp_text)
    _assert_html_kwargs(grp_kw)
    assert "Бер &lt;v5&gt;" in grp_text
    assert "/top" in grp_text
    assert "/dashboard" not in grp_text
    assert [b.callback_data for b in grp_kw["reply_markup"].inline_keyboard[0]] == [
        "stats:refresh",
        "top:7d:messages",
    ]

    # Regular DM /start
    dm = _msg_update(user_id=2, chat_id=2, chat_type="private")
    asyncio.run(handlers.start(dm, _make_admin_context()))
    dm_text, dm_kw = dm.message.replies[0]
    _assert_valid_html(dm_text)
    _assert_html_kwargs(dm_kw)
    assert "/dashboard" not in dm_text
    assert [b.callback_data for b in dm_kw["reply_markup"].inline_keyboard[0]] == [
        "stats:refresh"
    ]

    # Owner DM /start
    owner_dm = _msg_update(user_id=1, chat_id=1, chat_type="private")
    asyncio.run(handlers.start(owner_dm, _make_admin_context()))
    owner_text, owner_kw = owner_dm.message.replies[0]
    _assert_valid_html(owner_text)
    _assert_html_kwargs(owner_kw)
    assert "/dashboard" in owner_text
    assert "/access" in owner_text
    owner_cbs = [
        b.callback_data
        for row in owner_kw["reply_markup"].inline_keyboard
        for b in row
    ]
    assert owner_cbs == [
        "dashboard:overview:7d",
        "dashboard:system:7d",
        "access:view:users:0",
        "stats:refresh",
    ]


# ========== owner_private_required generalized refusal ==========


@pytest.mark.parametrize(
    "command_fn",
    [
        handlers.dashboard,
        handlers.health_command,
        handlers.access_command,
        handlers.allow_command,
        handlers.deny_command,
    ],
)
def test_owner_private_required_uses_generalized_refusal_in_group(monkeypatch, command_fn):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    upd = _msg_update(user_id=1, chat_id=-100, chat_type="supergroup")

    asyncio.run(command_fn(upd, SimpleNamespace(args=[])))

    assert len(upd.message.replies) == 1
    text, kwargs = upd.message.replies[0]
    assert text == "Эта команда доступна только владельцу в личном чате."
    _assert_html_kwargs(kwargs)


# ========== /stats + stats_callback ==========


def test_stats_command_and_refresh_not_modified_and_security(monkeypatch, isolated_db):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(handlers, "ADMIN_MODE", True)
    monkeypatch.setattr(handlers, "SUMMARY_INTERVAL", 5)

    key = "group_-100"
    state.histories[key] = _history(8)
    state.chat_tokens[key] = 50_000
    state.api_call_count[key] = 12
    state.set_random_reply_chance(15)

    # Non-admin member in group gets summary_eligible=True but can_admin=False.
    member_upd = _msg_update(user_id=42, chat_id=-100, chat_type="supergroup")
    asyncio.run(handlers.stats(member_upd, _make_admin_context(admin_ids=set())))
    text, kwargs = member_upd.message.replies[0]
    _assert_valid_html(text)
    _assert_html_kwargs(kwargs)
    member_cbs = [
        b.callback_data
        for row in kwargs["reply_markup"].inline_keyboard
        for b in row
    ]
    assert member_cbs == ["stats:summarize", "stats:refresh"]

    # Unauthorized stranger on stats:refresh is denied with alert.
    stranger_q = _FakeQuery(
        user_id=77, data="stats:refresh", chat_id=-999, chat_type="supergroup"
    )
    asyncio.run(
        handlers.stats_callback(
            SimpleNamespace(callback_query=stranger_q),
            _make_admin_context(),
        )
    )
    assert stranger_q.answers == [("Недоступно", {"show_alert": True})]
    assert stranger_q.edits == []

    # Authorized admin refresh succeeds with HTML + "Обновлено" toast.
    refresh_q = _FakeQuery(
        user_id=50, data="stats:refresh", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.stats_callback(
            SimpleNamespace(callback_query=refresh_q),
            _make_admin_context(admin_ids={50}),
        )
    )
    assert refresh_q.answers == [("Обновлено", {})]
    _assert_valid_html(refresh_q.edits[0]["text"])
    _assert_html_kwargs(refresh_q.edits[0])
    admin_cbs = [
        b.callback_data
        for row in refresh_q.edits[0]["reply_markup"].inline_keyboard
        for b in row
    ]
    assert admin_cbs == ["stats:summarize", "stats:clear", "stats:refresh"]

    # BadRequest("Message is not modified") is ignored gracefully with "Без изменений".
    same_q = _FakeQuery(
        user_id=50,
        data="stats:refresh",
        chat_id=-100,
        chat_type="supergroup",
        edit_error=BadRequest("Message is not modified"),
    )
    asyncio.run(
        handlers.stats_callback(
            SimpleNamespace(callback_query=same_q),
            _make_admin_context(admin_ids={50}),
        )
    )
    assert same_q.answers == [("Без изменений", {})]


def test_stats_callback_summarize_and_clear_enforce_admin_and_work(monkeypatch, isolated_db):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(handlers, "ADMIN_MODE", True)
    monkeypatch.setattr(handlers, "SUMMARY_INTERVAL", 4)

    key = "group_-100"
    state.histories[key] = _history(8)
    state.chat_tokens[key] = 20_000

    # Non-admin denied on stats:clear and stats:summarize.
    for action in ("stats:clear", "stats:summarize"):
        non_admin_q = _FakeQuery(
            user_id=42, data=action, chat_id=-100, chat_type="supergroup"
        )
        asyncio.run(
            handlers.stats_callback(
                SimpleNamespace(callback_query=non_admin_q),
                _make_admin_context(admin_ids=set()),
            )
        )
        assert non_admin_q.edits == []
        assert non_admin_q.answers[0][1] == {"show_alert": True}

    # Owner (even without group admin status when ADMIN_MODE=True) can open clear confirm.
    owner_clear_q = _FakeQuery(
        user_id=1, data="stats:clear", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.stats_callback(
            SimpleNamespace(callback_query=owner_clear_q),
            _make_admin_context(admin_ids=set()),
        )
    )
    _assert_valid_html(owner_clear_q.edits[0]["text"])
    _assert_html_kwargs(owner_clear_q.edits[0])
    assert "Очистить историю диалога" in owner_clear_q.edits[0]["text"]
    assert (
        owner_clear_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data
        == "clear:confirm:1"
    )

    # Admin runs stats:summarize -> compresses history under turn_lock and resets tokens.
    async def fake_summarize(history, *, key=None):
        return [{"role": "user", "content": "[Previous conversation summary: ok]"}] + history[-4:]

    monkeypatch.setattr(handlers, "summarize_history", fake_summarize)
    sum_q = _FakeQuery(
        user_id=50, data="stats:summarize", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.stats_callback(
            SimpleNamespace(callback_query=sum_q),
            _make_admin_context(admin_ids={50}),
        )
    )
    assert len(state.histories[key]) == 5
    assert key not in state.chat_tokens
    assert sum_q.answers == [("Сжимаю диалог...", {})]
    assert "Диалог сжат: 8 → 5" in sum_q.edits[-1]["text"]
    _assert_valid_html(sum_q.edits[-1]["text"])

    # Now history is too short (5 <= 4+1) -> alert without modifying card.
    short_q = _FakeQuery(
        user_id=50, data="stats:summarize", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.stats_callback(
            SimpleNamespace(callback_query=short_q),
            _make_admin_context(admin_ids={50}),
        )
    )
    assert short_q.edits == []
    assert short_q.answers[0][1] == {"show_alert": True}


def test_summarize_command_never_leaks_exception_details(monkeypatch, isolated_db):
    monkeypatch.setattr(handlers, "ADMIN_MODE", False)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers, "SUMMARY_INTERVAL", 2)

    key = "private_42"
    state.histories[key] = _history(6)

    async def exploding_summarize(history, *, key=None):
        raise RuntimeError("secret-api-key-12345 upstream boom")

    monkeypatch.setattr(handlers, "summarize_history", exploding_summarize)
    upd = _msg_update(user_id=42, chat_id=42, chat_type="private")
    asyncio.run(handlers.summarize_command(upd, SimpleNamespace()))

    assert len(upd.message.status_edits) == 1
    err_text, err_kwargs = upd.message.status_edits[0]
    assert err_text == "❌ Не удалось сжать диалог. Попробуйте позже."
    assert "secret-api-key" not in err_text
    assert "upstream boom" not in err_text
    _assert_html_kwargs(err_kwargs)


# ========== /top + top_callback ==========


def test_top_callback_rechecks_access_and_scopes_to_chat(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    render_calls = []

    def fake_render(chat_id, period="all", tab="messages"):
        render_calls.append((chat_id, period, tab))
        return f"<b>Top</b> {chat_id} {period} {tab}"

    monkeypatch.setattr(handlers.analytics_ui, "render_top", fake_render)

    # Unauthorized group rejected with alert.
    denied_q = _FakeQuery(
        user_id=77, data="top:7d:replies", chat_id=-999, chat_type="supergroup"
    )
    asyncio.run(
        handlers.top_callback(SimpleNamespace(callback_query=denied_q), SimpleNamespace())
    )
    assert denied_q.answers == [("Недоступно", {"show_alert": True})]
    assert render_calls == []

    # Authorized group switches period + tab cleanly.
    ok_q = _FakeQuery(
        user_id=77, data="top:7d:reactions", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.top_callback(SimpleNamespace(callback_query=ok_q), SimpleNamespace())
    )
    assert render_calls == [(-100, "7d", "reactions")]
    assert ok_q.answers == [("Обновлено", {})]
    _assert_valid_html(ok_q.edits[0]["text"])
    _assert_html_kwargs(ok_q.edits[0])
    assert ok_q.edits[0]["reply_markup"].inline_keyboard[0][1].style == KeyboardButtonStyle.PRIMARY
    assert ok_q.edits[0]["reply_markup"].inline_keyboard[1][2].style == KeyboardButtonStyle.PRIMARY

    # Not modified handled with "Без изменений".
    same_q = _FakeQuery(
        user_id=77,
        data="top:7d:reactions",
        chat_id=-100,
        chat_type="supergroup",
        edit_error=BadRequest("Message is not modified"),
    )
    asyncio.run(
        handlers.top_callback(SimpleNamespace(callback_query=same_q), SimpleNamespace())
    )
    assert same_q.answers == [("Без изменений", {})]


# ========== /random + random_callback ==========


def test_random_command_and_callback_admin_owner_and_validation(monkeypatch, isolated_db):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(handlers, "ADMIN_MODE", True)
    state.set_random_reply_chance(15)

    # /random without args renders card + preset keyboard.
    upd = _msg_update(user_id=50, chat_id=-100, chat_type="supergroup")
    asyncio.run(
        handlers.random_chance(upd, _make_admin_context(admin_ids={50}, args=[]))
    )
    text, kwargs = upd.message.replies[0]
    _assert_valid_html(text)
    _assert_html_kwargs(kwargs)
    assert "15%" in text
    assert kwargs["reply_markup"].inline_keyboard[0][2].style == KeyboardButtonStyle.PRIMARY

    # /random with valid numeric arg persists and renders card + keyboard.
    upd2 = _msg_update(user_id=50, chat_id=-100, chat_type="supergroup")
    asyncio.run(
        handlers.random_chance(upd2, _make_admin_context(admin_ids={50}, args=["30"]))
    )
    assert state.random_reply_chance == 30
    _assert_valid_html(upd2.message.replies[0][0])
    assert "30%" in upd2.message.replies[0][0]
    assert (
        upd2.message.replies[0][1]["reply_markup"].inline_keyboard[1][0].style
        == KeyboardButtonStyle.PRIMARY
    )

    # Non-admin rejected on random_callback with alert.
    non_admin_q = _FakeQuery(
        user_id=42, data="random:set:50", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.random_callback(
            SimpleNamespace(callback_query=non_admin_q),
            _make_admin_context(admin_ids=set()),
        )
    )
    assert non_admin_q.edits == []
    assert non_admin_q.answers[0][1] == {"show_alert": True}
    assert state.random_reply_chance == 30

    # Owner ALWAYS allowed even when ADMIN_MODE=True and owner not in admin_ids!
    owner_q = _FakeQuery(
        user_id=1, data="random:set:0", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.random_callback(
            SimpleNamespace(callback_query=owner_q),
            _make_admin_context(admin_ids=set()),
        )
    )
    assert state.random_reply_chance == 0
    assert owner_q.answers == [("Шанс: 0%", {})]
    _assert_valid_html(owner_q.edits[0]["text"])
    _assert_html_kwargs(owner_q.edits[0])
    assert (
        owner_q.edits[0]["reply_markup"].inline_keyboard[0][0].style
        == KeyboardButtonStyle.DANGER
    )

    # Out-of-range and malformed values rejected with alert.
    for bad_data in ("random:set:101", "random:set:-5", "random:set:abc", "random:bad:10"):
        bad_q = _FakeQuery(
            user_id=1, data=bad_data, chat_id=-100, chat_type="supergroup"
        )
        asyncio.run(
            handlers.random_callback(
                SimpleNamespace(callback_query=bad_q),
                _make_admin_context(admin_ids=set()),
            )
        )
        assert bad_q.edits == []
        assert bad_q.answers[0][1] == {"show_alert": True}


# ========== /clear + clear_callback ==========


def test_clear_callback_initiator_owner_cancel_confirm_and_buffers(monkeypatch, isolated_db):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(handlers, "ADMIN_MODE", True)

    key = "group_-100"
    state.histories[key] = _history(4)
    state.save_history(key)
    state.chat_tokens[key] = 9_999
    state.api_call_count[key] = 5

    # Another admin (user 60) cannot confirm user 50's clear prompt.
    other_admin_q = _FakeQuery(
        user_id=60, data="clear:confirm:50", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.clear_callback(
            SimpleNamespace(callback_query=other_admin_q),
            _make_admin_context(admin_ids={50, 60}),
        )
    )
    assert other_admin_q.edits == []
    assert other_admin_q.answers[0][1] == {"show_alert": True}
    assert key in state.histories

    # Initiator cancels -> history stays intact, message edited to "Отменено.".
    cancel_q = _FakeQuery(
        user_id=50, data="clear:cancel:50", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.clear_callback(
            SimpleNamespace(callback_query=cancel_q),
            _make_admin_context(admin_ids={50}),
        )
    )
    assert key in state.histories
    assert cancel_q.answers == [("Отменено", {})]
    assert cancel_q.edits[0]["text"] == "Отменено."
    assert cancel_q.edits[0]["reply_markup"] is None

    # Owner CAN confirm user 50's clear prompt (and discards pending buffers too).
    cancelled_tasks = []

    class _DummyTask:
        def cancel(self):
            cancelled_tasks.append(True)

    abandoned = []
    monkeypatch.setattr(
        handlers, "abandon_memory_sources", lambda ids: abandoned.extend(ids)
    )
    state.message_buffer["-100_50"] = {
        "task": _DummyTask(),
        "messages": [{"memory_source_id": 777}],
    }

    owner_confirm_q = _FakeQuery(
        user_id=1, data="clear:confirm:50", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.clear_callback(
            SimpleNamespace(callback_query=owner_confirm_q),
            _make_admin_context(admin_ids=set()),
        )
    )
    assert key not in state.histories
    assert key not in state.chat_tokens
    assert key not in state.api_call_count
    assert cancelled_tasks == [True]
    assert abandoned == [777]
    assert owner_confirm_q.answers == [("Очищено", {})]
    assert (
        owner_confirm_q.edits[0]["text"]
        == "✅ <b>История очищена</b>\n<blockquote>Долговременная память сохранена.</blockquote>"
    )
    assert owner_confirm_q.edits[0]["reply_markup"] is None
    _assert_html_kwargs(owner_confirm_q.edits[0])


# ========== /health + health_callback + dashboard not modified ==========


def test_health_callback_owner_only_refresh_and_not_modified(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)

    async def fake_collect(*, next_summary_run=None):
        return {"llm": {"provider": "deepseek", "model": "deepseek-flash"}}

    monkeypatch.setattr(handlers.health, "collect_health_snapshot", fake_collect)

    # Stranger rejected.
    stranger_q = _FakeQuery(user_id=99, data="health:refresh", chat_type="private")
    asyncio.run(
        handlers.health_callback(SimpleNamespace(callback_query=stranger_q), SimpleNamespace())
    )
    assert stranger_q.answers == [("Недоступно", {"show_alert": True})]
    assert stranger_q.edits == []

    # Owner in group rejected.
    grp_owner_q = _FakeQuery(
        user_id=1, data="health:refresh", chat_id=-100, chat_type="supergroup"
    )
    asyncio.run(
        handlers.health_callback(SimpleNamespace(callback_query=grp_owner_q), SimpleNamespace())
    )
    assert grp_owner_q.answers == [("Недоступно", {"show_alert": True})]

    # Owner in DM refreshes snapshot in place.
    ok_q = _FakeQuery(user_id=1, data="health:refresh", chat_id=1, chat_type="private")
    asyncio.run(
        handlers.health_callback(SimpleNamespace(callback_query=ok_q), SimpleNamespace())
    )
    assert ok_q.answers == [("Обновлено", {})]
    _assert_valid_html(ok_q.edits[0]["text"])
    _assert_html_kwargs(ok_q.edits[0])
    assert "deepseek-flash" in ok_q.edits[0]["text"]
    assert ok_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data == "health:refresh"

    # BadRequest("Message is not modified") -> "Без изменений".
    same_q = _FakeQuery(
        user_id=1,
        data="health:refresh",
        chat_id=1,
        chat_type="private",
        edit_error=BadRequest("Message is not modified"),
    )
    asyncio.run(
        handlers.health_callback(SimpleNamespace(callback_query=same_q), SimpleNamespace())
    )
    assert same_q.answers == [("Без изменений", {})]


def test_dashboard_callback_not_modified_toasts_without_raising(monkeypatch):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(
        handlers.analytics_ui,
        "render_dashboard",
        lambda page, period: ("<b>Panel</b>", None),
    )

    same_q = _FakeQuery(
        user_id=1,
        data="dashboard:overview:7d",
        chat_id=1,
        chat_type="private",
        edit_error=BadRequest("Message is not modified"),
    )
    asyncio.run(
        handlers.dashboard_callback(SimpleNamespace(callback_query=same_q), SimpleNamespace())
    )
    assert same_q.answers == [("Без изменений", {})]


# ========== /access panel & knock stateful callbacks ==========


def test_access_panel_callbacks_view_revoke_restore_and_owner_protection(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1, 200])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    # Attempting to revoke owner via forged callback is refused with alert.
    revoke_owner_q = _FakeQuery(user_id=1, data="access:revoke:user:1")
    asyncio.run(
        handlers.access_callback(
            SimpleNamespace(callback_query=revoke_owner_q), SimpleNamespace()
        )
    )
    assert revoke_owner_q.edits == []
    assert revoke_owner_q.answers[0][1] == {"show_alert": True}
    assert handlers._check_access_permissions(1, 1, False)

    # Revoke user 200 refreshes panel and shows restore button.
    revoke_q = _FakeQuery(user_id=1, data="access:revoke:user:200")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=revoke_q), SimpleNamespace())
    )
    assert not handlers._check_access_permissions(200, 200, False)
    assert revoke_q.answers == [("Доступ отозван", {})]
    _assert_valid_html(revoke_q.edits[0]["text"])
    _assert_html_kwargs(revoke_q.edits[0])
    assert "<code>200</code> · 🚫 отозван" in revoke_q.edits[0]["text"]
    all_cbs = [
        b.callback_data
        for row in revoke_q.edits[0]["reply_markup"].inline_keyboard
        for b in row
    ]
    assert "access:restore:user:200" in all_cbs

    # Restore user 200 returns them to active list.
    restore_q = _FakeQuery(user_id=1, data="access:restore:user:200")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=restore_q), SimpleNamespace())
    )
    assert handlers._check_access_permissions(200, 200, False)
    assert restore_q.answers == [("Доступ возвращён", {})]
    assert "Отозванные" not in restore_q.edits[0]["text"]

    # Switch to groups tab and revoke/restore group -100.
    view_g_q = _FakeQuery(user_id=1, data="access:view:groups:0")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=view_g_q), SimpleNamespace())
    )
    assert view_g_q.answers == [("Обновлено", {})]
    assert "<code>-100</code>" in view_g_q.edits[0]["text"]

    revoke_g_q = _FakeQuery(user_id=1, data="access:revoke:group:-100")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=revoke_g_q), SimpleNamespace())
    )
    assert not handlers._check_access_permissions(-100, 999, True)
    assert revoke_g_q.answers == [("Доступ отозван", {})]
    assert "<code>-100</code> · 🚫 отозван" in revoke_g_q.edits[0]["text"]


def test_knock_context_preserves_original_details_across_allow_revoke_ignore_and_lru(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    sent_messages = []

    async def fake_send_message(**kwargs):
        sent_messages.append(kwargs)

    bot = SimpleNamespace(send_message=fake_send_message)
    ctx = SimpleNamespace(bot=bot)

    # Unauthorized group mention triggers knock and caches metadata in _KNOCK_CONTEXT.
    grp_chat = SimpleNamespace(id=-777, type="supergroup", title="Крутой <Чат>")
    upd = SimpleNamespace(
        message=SimpleNamespace(text="@ber_bot пусти нас!"),
        effective_chat=grp_chat,
        effective_user=SimpleNamespace(
            id=601, first_name="Оля", last_name="К", username="olya_dev", is_bot=False
        ),
    )
    asyncio.run(handlers._notify_owner_knock(upd, ctx))

    assert len(sent_messages) == 1
    assert ("group", -777) in handlers._KNOCK_CONTEXT
    _assert_valid_html(sent_messages[0]["text"])
    _assert_html_kwargs(sent_messages[0])
    assert "Крутой &lt;Чат&gt;" in sent_messages[0]["text"]
    assert "@olya_dev" in sent_messages[0]["text"]
    assert "пусти нас!" in sent_messages[0]["text"]

    # 1. Owner allows -> original knock details preserved + verdict + Undo button.
    allow_q = _FakeQuery(user_id=1, data="access:allow:group:-777")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=allow_q), SimpleNamespace())
    )
    assert handlers._check_access_permissions(-777, 601, True)
    assert allow_q.answers == [("Доступ выдан", {})]
    allow_text = allow_q.edits[0]["text"]
    _assert_valid_html(allow_text)
    assert "Крутой &lt;Чат&gt;" in allow_text
    assert "@olya_dev" in allow_text
    assert "пусти нас!" in allow_text
    assert "✅ <b>Доступ выдан</b>" in allow_text
    assert (
        allow_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data
        == "access:revoke_knock:group:-777"
    )

    # 2. Owner clicks Undo (revoke_knock) -> revokes access, preserves details, shows Re-allow.
    undo_q = _FakeQuery(user_id=1, data="access:revoke_knock:group:-777")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=undo_q), SimpleNamespace())
    )
    assert not handlers._check_access_permissions(-777, 601, True)
    assert undo_q.answers == [("Доступ отозван", {})]
    undo_text = undo_q.edits[0]["text"]
    _assert_valid_html(undo_text)
    assert "Крутой &lt;Чат&gt;" in undo_text
    assert "пусти нас!" in undo_text
    assert "↩️ <b>Доступ отозван</b>" in undo_text
    assert (
        undo_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data
        == "access:allow:group:-777"
    )

    # 3. Verify bounded LRU cap (maxlen=200) and reset_knock_throttle clearing.
    for i in range(1, 250):
        handlers._remember_knock_context(
            ("user", i),
            {
                "kind": "user",
                "target_id": i,
                "actor_id": i,
                "actor_name": f"U{i}",
                "username": None,
                "chat_title": None,
                "preview": "hi",
            },
        )
    assert len(handlers._KNOCK_CONTEXT) == 200
    assert ("user", 1) not in handlers._KNOCK_CONTEXT
    assert ("user", 249) in handlers._KNOCK_CONTEXT

    handlers.reset_knock_throttle()
    assert len(handlers._KNOCK_CONTEXT) == 0

    # 4. Evicted / post-restart fallback still renders valid HTML + stateful keyboard.
    fallback_q = _FakeQuery(user_id=1, data="access:allow:group:-888")
    asyncio.run(
        handlers.access_callback(SimpleNamespace(callback_query=fallback_q), SimpleNamespace())
    )
    assert handlers._check_access_permissions(-888, 601, True)
    _assert_valid_html(fallback_q.edits[0]["text"])
    assert "<code>-888</code>" in fallback_q.edits[0]["text"]
    assert "✅ <b>Доступ выдан</b>" in fallback_q.edits[0]["text"]
    assert (
        fallback_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data
        == "access:revoke_knock:group:-888"
    )
