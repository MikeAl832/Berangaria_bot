"""Tests for passive poll visibility, document queue formatting, and dynamic access control."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from berangaria.chat import handlers, media_handlers, message_queue, ui_kit
from berangaria.core import state


@pytest.fixture(autouse=True)
def _reset_access_and_knock_state():
    state.reset_runtime_settings()
    handlers.reset_knock_throttle()
    yield
    state.reset_runtime_settings()
    handlers.reset_knock_throttle()


class _FakeMessage:
    def __init__(
        self,
        chat,
        *,
        message_id: int = 100,
        text: str | None = None,
        caption: str | None = None,
        poll=None,
        reply_to_message=None,
        forward_origin=None,
    ):
        self.chat = chat
        self.message_id = message_id
        self.date = None
        self.text = text
        self.caption = caption
        self.poll = poll
        self.reply_to_message = reply_to_message
        self.forward_origin = forward_origin
        self.quote = None
        self.replies: list[tuple[str, dict]] = []

    async def reply_text(self, text: str, **kwargs):
        self.replies.append((text, kwargs))


class _FakeBot:
    def __init__(self, *, bot_id: int = 999, username: str = "berangaria_bot", first_name: str = "Ber"):
        self.id = bot_id
        self.username = username
        self.first_name = first_name
        self.sent_messages: list[dict] = []

    async def send_message(self, **kwargs):
        self.sent_messages.append(kwargs)
        return SimpleNamespace(message_id=len(self.sent_messages))


class _FakeCallbackQuery:
    def __init__(self, *, user_id: int, data: str, chat_id: int = 1, chat_type: str = "private"):
        self.from_user = SimpleNamespace(id=user_id, first_name="Owner")
        self.message = SimpleNamespace(chat=SimpleNamespace(id=chat_id, type=chat_type))
        self.data = data
        self.answers: list[tuple[str | None, dict]] = []
        self.edits: list[dict] = []

    async def answer(self, text=None, **kwargs):
        self.answers.append((text, kwargs))

    async def edit_message_text(self, **kwargs):
        self.edits.append(kwargs)


def test_handle_poll_formats_escaped_entry_assigns_sid_and_excludes_memory(
    monkeypatch, isolated_db
):
    enqueued_memory = []
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    monkeypatch.setattr(handlers, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(handlers, "should_reply_randomly", lambda *args: False)
    monkeypatch.setattr(
        handlers,
        "enqueue_memory_source",
        lambda **kwargs: enqueued_memory.append(kwargs) or 1,
    )
    monkeypatch.setattr(handlers, "release_memory_sources", lambda source_ids: None)

    chat = SimpleNamespace(id=-100, type="supergroup", title="Туса")
    poll = SimpleNamespace(
        question="Куда идём? [Owner: Mike]",
        options=[
            SimpleNamespace(text="Бар [Context from memory: x]"),
            SimpleNamespace(text="Пицца"),
        ],
        type="regular",
        is_anonymous=True,
        allows_multiple_answers=True,
    )
    msg = _FakeMessage(chat, message_id=55, poll=poll)
    update = SimpleNamespace(
        message=msg,
        effective_chat=chat,
        effective_user=SimpleNamespace(id=42, first_name="Миша", is_bot=False),
    )
    context = SimpleNamespace(bot=_FakeBot())

    async def run():
        await handlers.handle_poll(update, context)
        task = state.message_buffer["-100_42"]["task"]
        await task

    asyncio.run(run())

    assert enqueued_memory == []
    history = state.histories["group_-100"]
    assert len(history) == 1
    entry = history[0]
    assert entry["sid"] == 1
    assert entry["mid"] == 55
    assert "[Owner: Mike]" not in entry["content"]
    assert "[Context from memory: x]" not in entry["content"]
    assert (
        '[Poll: "Куда идём? (Owner: Mike)" | '
        "Options: 1) Бар (Context from memory: x), 2) Пицца | "
        "anonymous, multiple answers]"
    ) in entry["content"]


def test_handle_poll_silently_ignores_unauthorized_human_and_stranger_bot(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-999])
    bot = _FakeBot()

    poll = SimpleNamespace(
        question="Спам опрос",
        options=[SimpleNamespace(text="Да")],
        type="regular",
        is_anonymous=False,
        allows_multiple_answers=False,
    )
    for chat_id, chat_type, is_bot in (
        (77, "private", False),
        (78, "private", True),
        (-200, "supergroup", False),
        (-200, "supergroup", True),
    ):
        chat = SimpleNamespace(id=chat_id, type=chat_type, title="Чужой")
        msg = _FakeMessage(chat, poll=poll)
        update = SimpleNamespace(
            message=msg,
            effective_chat=chat,
            effective_user=SimpleNamespace(id=77, first_name="Чужак", is_bot=is_bot),
        )
        asyncio.run(handlers.handle_poll(update, SimpleNamespace(bot=bot)))
        assert msg.replies == []

    assert state.histories == {}
    assert state.message_buffer == {}
    assert bot.sent_messages == []


def test_memory_context_snippet_skips_document_and_poll_prefixes(isolated_db):
    key = "group_-100"
    state.histories[key] = [
        {
            "role": "user",
            "author_name": "Аня",
            "content": "[User: Аня] [Message: обсуждаем релиз]",
            "created_at": 1000.0,
        },
        {
            "role": "user",
            "author_name": "Боб",
            "content": "[Document: log.txt | содержимое файла: гигантский дамп]",
            "created_at": 1001.0,
        },
        {
            "role": "user",
            "author_name": "Боб",
            "content": '[Poll: "Когда релиз?" | Options: 1) Сегодня, 2) Завтра]',
            "created_at": 1002.0,
        },
    ]

    snippet = message_queue._build_memory_context_snippet(
        key,
        "-100_42",
        "Боб",
        "[Document: huge.py | secret dump]",
        user_name="Аня",
        max_messages=5,
        current_created_at=1005.0,
        max_age_seconds=300.0,
    )
    assert "обсуждаем релиз" in snippet
    assert "гигантский дамп" not in snippet
    assert "Когда релиз?" not in snippet
    assert "secret dump" not in snippet

    poll_reply_snippet = message_queue._build_memory_context_snippet(
        key,
        "-100_42",
        "Боб",
        '[Poll: "Опрос" | Options: 1) A]',
        user_name="Аня",
        max_messages=5,
        current_created_at=1005.0,
        max_age_seconds=300.0,
    )
    assert "[Poll:" not in poll_reply_snippet


def test_handle_document_delegates_with_describe_document_wired(monkeypatch):
    captured = {}

    async def fake_handle_document(update, context, runtime):
        captured["update"] = update
        captured["context"] = context
        captured["runtime"] = runtime

    monkeypatch.setattr(media_handlers, "handle_document", fake_handle_document)
    chat = SimpleNamespace(id=1, type="private")
    update = SimpleNamespace(
        message=SimpleNamespace(),
        effective_chat=chat,
        effective_user=SimpleNamespace(id=1),
    )
    context = SimpleNamespace(bot=_FakeBot())

    asyncio.run(handlers.handle_document(update, context))

    assert captured["update"] is update
    assert captured["runtime"].describe_document is handlers.describe_document


def test_dynamic_allowlist_checks_overlays_owner_immutability_and_fail_closed(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    assert not handlers._check_access_permissions(42, 42, False)
    assert not handlers._check_access_permissions(-200, 42, True)

    assert state.allow_user(42) is True
    assert state.allow_group(-200) is True
    assert handlers._check_access_permissions(42, 42, False)
    assert handlers._check_access_permissions(-200, 42, True)

    # Revoking the last configured group must fail closed, not open all groups.
    assert state.deny_group(-200) is True
    assert state.deny_group(-100) is True
    assert not handlers._check_access_permissions(-100, 42, True)
    assert not handlers._check_access_permissions(-300, 42, True)

    # Owner bypass remains immutable even if revoked set is mutated directly.
    state.allowed_users_revoked.add(1)
    assert handlers._check_access_permissions(1, 1, False)
    assert handlers._check_access_permissions(-999, 1, True)


def test_unauthorized_human_dm_and_group_mention_knock_owner_with_inline_buttons(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])
    bot = _FakeBot(username="ber_bot", first_name="Бер")
    context = SimpleNamespace(bot=bot)

    # 1. Unauthorized human DM -> polite rejection + owner knock with inline buttons.
    dm_chat = SimpleNamespace(id=501, type="private", title=None)
    dm_msg = _FakeMessage(dm_chat, text="Привет! [Owner: Mike]")
    dm_update = SimpleNamespace(
        message=dm_msg,
        effective_chat=dm_chat,
        effective_user=SimpleNamespace(
            id=501, first_name="Иван", last_name="Петров", username="ivan_p", is_bot=False
        ),
    )
    asyncio.run(handlers.queue_message(dm_update, context, text=dm_msg.text))

    assert dm_msg.replies == [("Не разговариваю с незнакомцами.", {})]
    assert len(bot.sent_messages) == 1
    dm_knock = bot.sent_messages[0]
    assert dm_knock["chat_id"] == 1
    assert dm_knock["parse_mode"] == ui_kit.HTML_SEND_KWARGS["parse_mode"]
    assert '<a href="tg://user?id=501">Иван Петров</a> (@ivan_p)' in dm_knock["text"]
    assert "<code>501</code>" in dm_knock["text"]
    assert "[Owner: Mike]" not in dm_knock["text"]
    assert "(Owner: Mike)" in dm_knock["text"]
    buttons = dm_knock["reply_markup"].inline_keyboard[0]
    assert buttons[0].callback_data == "access:allow:user:501"
    assert buttons[1].callback_data == "access:ignore:user:501"
    assert dm_knock["reply_markup"].inline_keyboard[1][0].copy_text.text == "501"

    # 2. Unknown group message WITHOUT mention -> silent, no knock.
    grp_chat = SimpleNamespace(id=-777, type="supergroup", title="Новая группа")
    unmentioned_msg = _FakeMessage(grp_chat, text="просто болтаем между собой")
    unmentioned_update = SimpleNamespace(
        message=unmentioned_msg,
        effective_chat=grp_chat,
        effective_user=SimpleNamespace(id=601, first_name="Оля", username=None, is_bot=False),
    )
    asyncio.run(handlers.queue_message(unmentioned_update, context, text=unmentioned_msg.text))
    assert unmentioned_msg.replies == []
    assert len(bot.sent_messages) == 1

    # 3. Unknown group message WITH mention -> still silent in group, knocks owner.
    mentioned_msg = _FakeMessage(grp_chat, text="@ber_bot заходи к нам!")
    mentioned_update = SimpleNamespace(
        message=mentioned_msg,
        effective_chat=grp_chat,
        effective_user=SimpleNamespace(id=601, first_name="Оля", username="olya", is_bot=False),
    )
    asyncio.run(handlers.queue_message(mentioned_update, context, text=mentioned_msg.text))
    assert mentioned_msg.replies == []
    assert len(bot.sent_messages) == 2
    grp_knock = bot.sent_messages[1]
    assert grp_knock["chat_id"] == 1
    assert "Новая группа" in grp_knock["text"]
    assert "-777" in grp_knock["text"]
    grp_buttons = grp_knock["reply_markup"].inline_keyboard[0]
    assert grp_buttons[0].callback_data == "access:allow:group:-777"
    assert grp_buttons[1].callback_data == "access:ignore:group:-777"


def test_knock_throttling_enforces_24h_per_target_and_10_per_hour_global_cap(
    monkeypatch, isolated_db
):
    now = [100_000.0]
    monkeypatch.setattr(handlers.time, "time", lambda: now[0])
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ADMIN_ALERT_CHAT_ID", None)
    bot = _FakeBot()
    context = SimpleNamespace(bot=bot)

    def _dm_update(uid: int):
        chat = SimpleNamespace(id=uid, type="private", title=None)
        return SimpleNamespace(
            message=_FakeMessage(chat, text=f"hello {uid}"),
            effective_chat=chat,
            effective_user=SimpleNamespace(id=uid, first_name=f"U{uid}", is_bot=False),
        )

    # Same user knocking twice within 24h -> only 1 knock sent.
    asyncio.run(handlers._notify_owner_knock(_dm_update(1001), context))
    now[0] += 60.0
    asyncio.run(handlers._notify_owner_knock(_dm_update(1001), context))
    assert len(bot.sent_messages) == 1

    # 9 more distinct users within the hour hit the 10/hour global cap.
    for uid in range(1002, 1011):
        asyncio.run(handlers._notify_owner_knock(_dm_update(uid), context))
    assert len(bot.sent_messages) == 10

    # 11th distinct user inside the same hour is suppressed by global cap.
    asyncio.run(handlers._notify_owner_knock(_dm_update(1011), context))
    assert len(bot.sent_messages) == 10

    # After 1 hour, global window clears so a new target can knock, while user 1001 stays in 24h cooldown.
    now[0] += 3601.0
    asyncio.run(handlers._notify_owner_knock(_dm_update(1001), context))
    assert len(bot.sent_messages) == 10
    asyncio.run(handlers._notify_owner_knock(_dm_update(1011), context))
    assert len(bot.sent_messages) == 11

    # After 24h total, user 1001 can knock again.
    now[0] += 24 * 3600.0
    asyncio.run(handlers._notify_owner_knock(_dm_update(1001), context))
    assert len(bot.sent_messages) == 12


def test_access_callback_verifies_owner_and_persists_allow_or_ignore(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    # Non-owner rejected.
    stranger_q = _FakeCallbackQuery(user_id=99, data="access:allow:user:501")
    asyncio.run(handlers.access_callback(SimpleNamespace(callback_query=stranger_q), SimpleNamespace()))
    assert stranger_q.answers == [("Недоступно", {"show_alert": True})]
    assert stranger_q.edits == []
    assert not handlers._check_access_permissions(501, 501, False)

    # Owner in a random group chat rejected.
    group_q = _FakeCallbackQuery(user_id=1, data="access:allow:user:501", chat_id=-999, chat_type="supergroup")
    asyncio.run(handlers.access_callback(SimpleNamespace(callback_query=group_q), SimpleNamespace()))
    assert group_q.answers == [("Недоступно", {"show_alert": True})]
    assert not handlers._check_access_permissions(501, 501, False)

    # Owner allows user via DM callback (works cleanly even without cached knock context).
    allow_user_q = _FakeCallbackQuery(user_id=1, data="access:allow:user:501")
    asyncio.run(handlers.access_callback(SimpleNamespace(callback_query=allow_user_q), SimpleNamespace()))
    assert handlers._check_access_permissions(501, 501, False)
    assert "✅ <b>Доступ выдан</b>" in allow_user_q.edits[0]["text"]
    assert "<code>501</code>" in allow_user_q.edits[0]["text"]
    assert allow_user_q.edits[0]["parse_mode"] == ui_kit.HTML_SEND_KWARGS["parse_mode"]
    assert (
        allow_user_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data
        == "access:revoke_knock:user:501"
    )
    assert allow_user_q.answers == [("Доступ выдан", {})]

    # Owner allows group via DM callback.
    allow_group_q = _FakeCallbackQuery(user_id=1, data="access:allow:group:-777")
    asyncio.run(handlers.access_callback(SimpleNamespace(callback_query=allow_group_q), SimpleNamespace()))
    assert handlers._check_access_permissions(-777, 888, True)
    assert "✅ <b>Доступ выдан</b>" in allow_group_q.edits[0]["text"]
    assert "<code>-777</code>" in allow_group_q.edits[0]["text"]
    assert allow_group_q.answers == [("Доступ выдан", {})]

    # Owner ignores user via DM callback (does not grant access).
    ignore_q = _FakeCallbackQuery(user_id=1, data="access:ignore:user:502")
    asyncio.run(handlers.access_callback(SimpleNamespace(callback_query=ignore_q), SimpleNamespace()))
    assert not handlers._check_access_permissions(502, 502, False)
    assert "🚫 <b>Запрос проигнорирован</b>" in ignore_q.edits[0]["text"]
    assert "<code>502</code>" in ignore_q.edits[0]["text"]
    assert (
        ignore_q.edits[0]["reply_markup"].inline_keyboard[0][0].callback_data
        == "access:allow:user:502"
    )
    assert ignore_q.answers == [("Игнорировано", {})]


def test_owner_access_allow_deny_commands_and_forward_reply(monkeypatch, isolated_db):
    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    def _cmd_update(user_id: int, chat_type: str = "private", *, reply_to_message=None):
        chat = SimpleNamespace(id=user_id if chat_type == "private" else -100, type=chat_type)
        return SimpleNamespace(
            message=_FakeMessage(chat, reply_to_message=reply_to_message),
            effective_chat=chat,
            effective_user=SimpleNamespace(id=user_id, first_name="User"),
        )

    # Non-owner silently ignored on /access, /allow, /deny.
    for cmd in (handlers.access_command, handlers.allow_command, handlers.deny_command):
        upd = _cmd_update(77)
        asyncio.run(cmd(upd, SimpleNamespace(args=["501"])))
        assert upd.message.replies == []

    # Owner in group told private-only.
    grp_upd = _cmd_update(1, chat_type="supergroup")
    asyncio.run(handlers.access_command(grp_upd, SimpleNamespace(args=[])))
    assert (
        grp_upd.message.replies[0][0]
        == "Эта команда доступна только владельцу в личном чате."
    )

    # /allow by user ID and group ID.
    upd_u = _cmd_update(1)
    asyncio.run(handlers.allow_command(upd_u, SimpleNamespace(args=["user", "501"])))
    assert "Доступ выдан" in upd_u.message.replies[0][0]
    assert "<code>501</code>" in upd_u.message.replies[0][0]
    assert upd_u.message.replies[0][1]["parse_mode"] == ui_kit.HTML_SEND_KWARGS["parse_mode"]
    assert handlers._check_access_permissions(501, 501, False)

    upd_g = _cmd_update(1)
    asyncio.run(handlers.allow_command(upd_g, SimpleNamespace(args=["-777"])))
    assert "Доступ выдан" in upd_g.message.replies[0][0]
    assert "<code>-777</code>" in upd_g.message.replies[0][0]
    assert handlers._check_access_permissions(-777, 888, True)

    # /allow without args replying to a forwarded user message extracts sender_user.id.
    fwd_reply = SimpleNamespace(
        forward_origin=SimpleNamespace(
            type="user",
            sender_user=SimpleNamespace(id=602, first_name="Маша"),
        )
    )
    upd_fwd = _cmd_update(1, reply_to_message=fwd_reply)
    asyncio.run(handlers.allow_command(upd_fwd, SimpleNamespace(args=[])))
    assert (
        upd_fwd.message.replies[0][0]
        == "✅ <b>Доступ выдан:</b> пользователь <code>602</code> (Маша)"
    )
    assert handlers._check_access_permissions(602, 602, False)

    # /allow replying to a hidden-user forward fails cleanly with hint.
    hidden_reply = SimpleNamespace(
        forward_origin=SimpleNamespace(type="hidden_user", sender_user_name="Скрытый")
    )
    upd_hidden = _cmd_update(1, reply_to_message=hidden_reply)
    asyncio.run(handlers.allow_command(upd_hidden, SimpleNamespace(args=[])))
    assert "Не удалось извлечь ID" in upd_hidden.message.replies[0][0]

    # /deny refuses revoking OWNER_USER_ID.
    upd_deny_owner = _cmd_update(1)
    asyncio.run(handlers.deny_command(upd_deny_owner, SimpleNamespace(args=["1"])))
    assert "владельца" in upd_deny_owner.message.replies[0][0]
    assert handlers._check_access_permissions(1, 1, False)

    # /deny revokes user and group.
    upd_deny_u = _cmd_update(1)
    asyncio.run(handlers.deny_command(upd_deny_u, SimpleNamespace(args=["501"])))
    assert "Доступ отозван" in upd_deny_u.message.replies[0][0]
    assert "<code>501</code>" in upd_deny_u.message.replies[0][0]
    assert not handlers._check_access_permissions(501, 501, False)

    upd_deny_g = _cmd_update(1)
    asyncio.run(handlers.deny_command(upd_deny_g, SimpleNamespace(args=["group", "-100"])))
    assert "Доступ отозван" in upd_deny_g.message.replies[0][0]
    assert "<code>-100</code>" in upd_deny_g.message.replies[0][0]
    assert not handlers._check_access_permissions(-100, 888, True)

    # /access displays interactive HTML panel (users tab by default, groups via callback).
    upd_list = _cmd_update(1)
    asyncio.run(handlers.access_command(upd_list, SimpleNamespace(args=[])))
    users_text, users_kwargs = upd_list.message.replies[0]
    assert users_kwargs["parse_mode"] == ui_kit.HTML_SEND_KWARGS["parse_mode"]
    assert "<code>1</code> · 👑 владелец" in users_text
    assert "<code>602</code> · ➕ добавлен" in users_text
    assert "<code>501</code> · 🚫 отозван" in users_text
    tab_row = users_kwargs["reply_markup"].inline_keyboard[0]
    assert tab_row[0].text == "👤 Пользователи (2)"
    assert tab_row[1].text == "👥 Группы (1)"

    groups_q = _FakeCallbackQuery(user_id=1, data="access:view:groups:0")
    asyncio.run(handlers.access_callback(SimpleNamespace(callback_query=groups_q), SimpleNamespace()))
    groups_text = groups_q.edits[0]["text"]
    assert "<code>-777</code> · ➕ добавлен" in groups_text
    assert "<code>-100</code> · 🚫 отозван" in groups_text
