"""Unit tests for ``ui_kit`` and ``ui_panels`` Telegram HTML / Bot API 10.0 builders."""

from __future__ import annotations

from html.parser import HTMLParser

import pytest
from telegram import CopyTextButton, InlineKeyboardButton, LinkPreviewOptions
from telegram.constants import KeyboardButtonStyle, ParseMode

from berangaria.chat import ui_kit, ui_panels

_TELEGRAM_ALLOWED_TAGS = {"b", "i", "code", "pre", "blockquote", "a"}


class _TelegramHTMLValidator(HTMLParser):
    """Minimal validator verifying balanced Telegram HTML tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in _TELEGRAM_ALLOWED_TAGS, f"Unexpected HTML tag: <{tag}>"
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack, f"Unexpected closing tag </{tag}> with empty stack"
        opened = self.stack.pop()
        assert opened == tag, f"Mismatched tags: opened <{opened}>, closed </{tag}>"


def _assert_valid_telegram_html(text: str) -> None:
    parser = _TelegramHTMLValidator()
    parser.feed(text)
    parser.close()
    assert parser.stack == [], f"Unclosed HTML tags: {parser.stack}"


def _all_buttons(markup) -> list[InlineKeyboardButton]:
    return [button for row in markup.inline_keyboard for button in row]


def _assert_callbacks_under_64_bytes(markup) -> None:
    for button in _all_buttons(markup):
        if button.callback_data is not None:
            raw = str(button.callback_data).encode("utf-8")
            assert len(raw) <= 64, f"callback_data exceeds 64 bytes: {button.callback_data!r}"


# ========== ui_kit tests ==========


def test_html_formatting_helpers_escape_and_compose():
    assert ui_kit.esc('<script>&"x"\'</script>') == (
        "&lt;script&gt;&amp;&quot;x&quot;&#x27;&lt;/script&gt;"
    )
    assert ui_kit.esc(12345) == "12345"
    assert ui_kit.code("a < b & c") == "<code>a &lt; b &amp; c</code>"
    assert ui_kit.pre("line1\n<tag>") == "<pre>line1\n&lt;tag&gt;</pre>"

    quote = ui_kit.blockquote(["one", "two"])
    assert quote == "<blockquote>one\ntwo</blockquote>"
    exp = ui_kit.blockquote(["secret"], expandable=True)
    assert exp == "<blockquote expandable>secret</blockquote>"

    rendered_card = ui_kit.card("Title", ["<b>bold</b>", "line 2"])
    assert rendered_card == "<b>Title</b>\n<blockquote><b>bold</b>\nline 2</blockquote>"
    _assert_valid_telegram_html(rendered_card)

    exp_card = ui_kit.card("Err", ["details"], expandable=True)
    assert exp_card == "<b>Err</b>\n<blockquote expandable>details</blockquote>"
    _assert_valid_telegram_html(exp_card)

    link = ui_kit.user_link(42, 'Bob <"Admin">')
    assert link == '<a href="tg://user?id=42">Bob &lt;&quot;Admin&quot;&gt;</a>'
    _assert_valid_telegram_html(link)


def test_bar_clamping_and_edge_cases():
    assert ui_kit.bar(0.0) == "▱" * 10
    assert ui_kit.bar(0.5) == "▰▰▰▰▰▱▱▱▱▱"
    assert ui_kit.bar(1.0) == "▰" * 10
    assert ui_kit.bar(-0.4) == "▱" * 10
    assert ui_kit.bar(2.5) == "▰" * 10
    assert ui_kit.bar(float("nan")) == "▱" * 10
    assert ui_kit.bar(float("inf")) == "▰" * 10
    assert ui_kit.bar(float("-inf")) == "▱" * 10
    assert ui_kit.bar(0.5, width=4, filled="█", empty="░") == "██░░"
    assert ui_kit.bar(0.5, width=0) == ""


def test_html_send_kwargs_and_styled_buttons(monkeypatch):
    assert ui_kit.HTML_SEND_KWARGS["parse_mode"] == ParseMode.HTML
    preview = ui_kit.HTML_SEND_KWARGS["link_preview_options"]
    assert isinstance(preview, LinkPreviewOptions)
    assert preview.is_disabled is True

    neutral = ui_kit.btn("Neutral", "cb:neutral")
    assert neutral.style is None
    assert "style" not in neutral.to_dict()

    primary = ui_kit.btn_primary("Primary", "cb:primary")
    success = ui_kit.btn_success("Success", "cb:success")
    danger = ui_kit.btn_danger("Danger", "cb:danger")
    assert primary.style == KeyboardButtonStyle.PRIMARY
    assert success.style == KeyboardButtonStyle.SUCCESS
    assert danger.style == KeyboardButtonStyle.DANGER

    # Verify btn(..., style=None) literally omits the style kwarg.
    recorded_kwargs: list[dict] = []

    def spy_ikb(*args, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        return InlineKeyboardButton(*args, **kwargs)

    monkeypatch.setattr(ui_kit, "InlineKeyboardButton", spy_ikb)
    ui_kit.btn("Plain", "cb:1")
    ui_kit.btn("Styled", "cb:2", style=KeyboardButtonStyle.PRIMARY)
    assert "style" not in recorded_kwargs[0]
    assert recorded_kwargs[1]["style"] == KeyboardButtonStyle.PRIMARY


def test_btn_copy_uses_copy_text_button_and_truncates_to_256():
    short = ui_kit.btn_copy("📋 ID", "12345")
    assert isinstance(short.copy_text, CopyTextButton)
    assert short.copy_text.text == "12345"
    assert short.callback_data is None

    long_val = "x" * 400
    clipped = ui_kit.btn_copy("📋 Copy", long_val)
    assert isinstance(clipped.copy_text, CopyTextButton)
    assert len(clipped.copy_text.text) == 256


# ========== ui_panels: /start ==========


def test_start_card_and_keyboard_match_app_command_scopes():
    group_text = ui_panels.render_start_card(
        is_group=True, is_owner_private=False, bot_name="Бер <Bot>"
    )
    _assert_valid_telegram_html(group_text)
    assert "Бер &lt;Bot&gt;" in group_text
    for cmd in ("/stats", "/top", "/random", "/summarize", "/clear", "/ping"):
        assert cmd in group_text
    for owner_cmd in ("/dashboard", "/health", "/access", "/allow", "/deny", "/steal", "/addpack"):
        assert owner_cmd not in group_text

    group_kb = ui_panels.start_keyboard(is_group=True, is_owner_private=False)
    _assert_callbacks_under_64_bytes(group_kb)
    group_cbs = [(b.text, b.callback_data) for b in _all_buttons(group_kb)]
    assert ("📊 Статистика", "stats:refresh") in group_cbs
    assert ("🏆 Топ", "top:7d:messages") in group_cbs

    dm_text = ui_panels.render_start_card(is_group=False, is_owner_private=False)
    _assert_valid_telegram_html(dm_text)
    for cmd in ("/stats", "/summarize", "/clear", "/ping"):
        assert cmd in dm_text
    assert "/top" not in dm_text
    assert "/random" not in dm_text
    assert "/dashboard" not in dm_text

    dm_kb = ui_panels.start_keyboard(is_group=False, is_owner_private=False)
    dm_cbs = [b.callback_data for b in _all_buttons(dm_kb)]
    assert dm_cbs == ["stats:refresh"]

    owner_text = ui_panels.render_start_card(is_group=False, is_owner_private=True)
    _assert_valid_telegram_html(owner_text)
    for cmd in (
        "/dashboard",
        "/health",
        "/access",
        "/allow",
        "/deny",
        "/steal",
        "/addpack",
    ):
        assert cmd in owner_text
    assert "/random" not in owner_text

    owner_kb = ui_panels.start_keyboard(is_group=False, is_owner_private=True)
    _assert_callbacks_under_64_bytes(owner_kb)
    owner_cbs = {b.callback_data: b for b in _all_buttons(owner_kb)}
    assert "dashboard:overview:7d" in owner_cbs
    assert owner_cbs["dashboard:overview:7d"].style == KeyboardButtonStyle.PRIMARY
    assert "dashboard:system:7d" in owner_cbs
    assert "access:view:users:0" in owner_cbs

    # Contradictory flags (is_group=True + is_owner_private=True) stay strictly group-scoped.
    safe_group = ui_panels.render_start_card(is_group=True, is_owner_private=True)
    assert "/dashboard" not in safe_group


# ========== ui_panels: /stats ==========


def test_stats_card_fill_bar_warning_and_dm_omission():
    # 50% of 85% auto-summary threshold (= 42_500 of 85_000 when max=100_000).
    mid_dm = ui_panels.render_stats_card(
        message_count=12,
        total_tokens=42_500,
        max_tokens=100_000,
        api_calls=5,
        is_group=False,
        random_reply_chance=15,
        summary_eligible=False,
    )
    _assert_valid_telegram_html(mid_dm)
    assert "[▰▰▰▰▰▱▱▱▱▱] 50%" in mid_dm
    assert "⚠️" not in mid_dm
    assert "случайного ответа" not in mid_dm
    assert "15%" not in mid_dm

    # At >= 80% of threshold (68_000 / 85_000 = 80%), warning badge must appear.
    warn_group = ui_panels.render_stats_card(
        message_count=40,
        total_tokens=68_000,
        max_tokens=100_000,
        api_calls=20,
        is_group=True,
        random_reply_chance=25,
        summary_eligible=True,
    )
    _assert_valid_telegram_html(warn_group)
    assert "[▰▰▰▰▰▰▰▰▱▱] 80%" in warn_group
    assert "⚠️" in warn_group
    assert "25%" in warn_group
    assert "/summarize" in warn_group

    # Zero max_tokens must not divide by zero.
    zero_max = ui_panels.render_stats_card(
        message_count=0,
        total_tokens=0,
        max_tokens=0,
        api_calls=0,
        is_group=False,
        random_reply_chance=0,
        summary_eligible=False,
    )
    _assert_valid_telegram_html(zero_max)
    assert "[▱▱▱▱▱▱▱▱▱▱] 0%" in zero_max


@pytest.mark.parametrize(
    ("summary_eligible", "can_admin", "expected_cbs"),
    [
        (False, False, ["stats:refresh"]),
        (True, False, ["stats:summarize", "stats:refresh"]),
        (False, True, ["stats:clear", "stats:refresh"]),
        (True, True, ["stats:summarize", "stats:clear", "stats:refresh"]),
    ],
)
def test_stats_keyboard_combinations(summary_eligible, can_admin, expected_cbs):
    kb = ui_panels.stats_keyboard(summary_eligible=summary_eligible, can_admin=can_admin)
    _assert_callbacks_under_64_bytes(kb)
    cbs = [b.callback_data for b in _all_buttons(kb)]
    assert cbs == expected_cbs


# ========== ui_panels: /random ==========


def test_random_card_and_keyboard_styles():
    off_text = ui_panels.render_random_card(0)
    _assert_valid_telegram_html(off_text)
    assert "выключено" in off_text

    kb_off = ui_panels.random_keyboard(0)
    _assert_callbacks_under_64_bytes(kb_off)
    assert [len(row) for row in kb_off.inline_keyboard] == [3, 3]
    off_buttons = {b.callback_data: b for b in _all_buttons(kb_off)}
    assert off_buttons["random:set:0"].text == "0% Выкл"
    assert off_buttons["random:set:0"].style == KeyboardButtonStyle.DANGER
    assert all(
        b.style is None for cb, b in off_buttons.items() if cb != "random:set:0"
    )

    on_text = ui_panels.render_random_card(15)
    _assert_valid_telegram_html(on_text)
    assert "15%" in on_text

    kb_15 = ui_panels.random_keyboard(15)
    on_buttons = {b.callback_data: b for b in _all_buttons(kb_15)}
    assert on_buttons["random:set:0"].style is None
    assert on_buttons["random:set:15"].style == KeyboardButtonStyle.PRIMARY
    assert all(
        b.style is None for cb, b in on_buttons.items() if cb != "random:set:15"
    )

    # Non-preset custom value leaves all preset buttons neutral.
    kb_custom = ui_panels.random_keyboard(22)
    assert all(b.style is None for b in _all_buttons(kb_custom))


# ========== ui_panels: /clear confirmation ==========


def test_clear_confirm_card_and_keyboard():
    text = ui_panels.render_clear_confirm(message_count=34, total_tokens=12_500)
    _assert_valid_telegram_html(text)
    assert "34" in text
    assert "12 500" in text
    assert "Долговременная память не затрагивается" in text

    kb = ui_panels.clear_confirm_keyboard(42)
    _assert_callbacks_under_64_bytes(kb)
    buttons = _all_buttons(kb)
    assert len(buttons) == 2
    assert buttons[0].text == "🗑 Очистить"
    assert buttons[0].callback_data == "clear:confirm:42"
    assert buttons[0].style == KeyboardButtonStyle.DANGER
    assert buttons[1].text == "Отмена"
    assert buttons[1].callback_data == "clear:cancel:42"
    assert buttons[1].style is None


# ========== ui_panels: /access panel ==========


def test_access_panel_users_protects_owner_and_renders_badges():
    text, kb = ui_panels.render_access_panel(
        tab="users",
        page=0,
        base_ids=[1, 2],
        extra_ids=[3],
        revoked_ids=[1, 4],  # owner=1 passed in revoked must still stay active!
        owner_id=1,
        page_size=10,
    )
    _assert_valid_telegram_html(text)
    assert 'href="tg://user?id=1"' in text
    assert "<code>1</code>" in text
    assert "👑 владелец" in text
    assert "➕ добавлен" in text
    assert "🚫 отозван" in text

    _assert_callbacks_under_64_bytes(kb)
    tab_row = kb.inline_keyboard[0]
    assert tab_row[0].callback_data == "access:view:users:0"
    assert tab_row[0].style == KeyboardButtonStyle.PRIMARY
    assert tab_row[0].text == "👤 Пользователи (3)"
    assert tab_row[1].callback_data == "access:view:groups:0"
    assert tab_row[1].style is None
    by_cb = {b.callback_data: b for b in _all_buttons(kb)}
    # Owner must NEVER have a revoke button.
    assert "access:revoke:user:1" not in by_cb
    assert "access:restore:user:1" not in by_cb
    assert by_cb["access:revoke:user:2"].style == KeyboardButtonStyle.DANGER
    assert by_cb["access:revoke:user:3"].style == KeyboardButtonStyle.DANGER
    assert by_cb["access:restore:user:4"].style == KeyboardButtonStyle.SUCCESS
    footer_row = kb.inline_keyboard[-1]
    assert footer_row[0].callback_data == "access:view:users:0"
    assert footer_row[1].callback_data == "dashboard:overview:7d"


def test_access_panel_groups_hides_empty_sections_and_paginates():
    # Active-only groups -> no revoked section header.
    active_only_text, active_only_kb = ui_panels.render_access_panel(
        tab="groups",
        page=0,
        base_ids=[-1001, -1002],
        extra_ids=[-1003],
        revoked_ids=[],
        owner_id=42,  # ignored on groups tab
        page_size=5,
        other_count=7,
    )
    _assert_valid_telegram_html(active_only_text)
    assert "Отозванные" not in active_only_text
    assert "<code>-1001</code>" in active_only_text
    assert "tg://user" not in active_only_text
    tab_row = active_only_kb.inline_keyboard[0]
    assert tab_row[0].text == "👤 Пользователи (7)"
    assert tab_row[0].callback_data == "access:view:users:0"
    assert tab_row[0].style is None
    assert tab_row[1].text == "👥 Группы (3)"
    assert tab_row[1].callback_data == "access:view:groups:0"
    assert tab_row[1].style == KeyboardButtonStyle.PRIMARY
    by_cb = {b.callback_data: b for b in _all_buttons(active_only_kb)}
    assert "access:revoke:group:-1001" in by_cb
    assert "access:revoke:group:-1003" in by_cb
    # Single page -> no pagination arrows.
    assert not any(b.text in {"◀️", "▶️"} for b in _all_buttons(active_only_kb))

    # Empty list -> clean empty message, no Активные / Отозванные blocks.
    empty_text, _ = ui_panels.render_access_panel(
        tab="groups", page=0, base_ids=[], extra_ids=[], revoked_ids=[]
    )
    _assert_valid_telegram_html(empty_text)
    assert "Список пока пуст" in empty_text
    assert "Активные" not in empty_text
    assert "Отозванные" not in empty_text

    # Multi-page pagination & clamping with huge 64-bit IDs.
    big_ids = [-1001234567890 - i for i in range(7)]
    page0_text, page0_kb = ui_panels.render_access_panel(
        tab="groups", page=0, base_ids=big_ids, extra_ids=[], revoked_ids=[], page_size=3
    )
    _assert_valid_telegram_html(page0_text)
    _assert_callbacks_under_64_bytes(page0_kb)
    assert "стр. 1/3" in page0_text
    p0_cbs = {b.callback_data for b in _all_buttons(page0_kb)}
    assert "access:view:groups:1" in p0_cbs
    assert not any(b.text == "◀️" for b in _all_buttons(page0_kb))

    page2_text, page2_kb = ui_panels.render_access_panel(
        tab="groups", page=99, base_ids=big_ids, extra_ids=[], revoked_ids=[], page_size=3
    )
    assert "стр. 3/3" in page2_text
    p2_cbs = {b.callback_data for b in _all_buttons(page2_kb)}
    assert "access:view:groups:1" in p2_cbs
    assert not any(b.text == "▶️" for b in _all_buttons(page2_kb))


# ========== ui_panels: knock notifications ==========


def test_knock_card_and_keyboard_state_transitions_and_escaping():
    kwargs = {
        "kind": "group",
        "target_id": -1009876543210,
        "actor_id": 777,
        "actor_name": "Alice <script>",
        "username": "@alice_dev",
        "chat_title": "Ops & <Alerts>",
        "preview": "Привет <боту> " + ("а" * 220),
    }

    pending_text = ui_panels.render_knock_card(**kwargs, verdict=None)
    _assert_valid_telegram_html(pending_text)
    assert "Ops &amp; &lt;Alerts&gt;" in pending_text
    assert "Alice &lt;script&gt;" in pending_text
    assert "@alice_dev" in pending_text
    assert "<code>-1009876543210</code>" in pending_text
    assert 'href="tg://user?id=777"' in pending_text
    assert "..." in pending_text
    assert "<script>" not in pending_text

    pending_kb = ui_panels.knock_keyboard(kind="group", target_id=-1009876543210, verdict=None)
    _assert_callbacks_under_64_bytes(pending_kb)
    assert [len(row) for row in pending_kb.inline_keyboard] == [2, 1]
    assert pending_kb.inline_keyboard[0][0].style == KeyboardButtonStyle.SUCCESS
    assert pending_kb.inline_keyboard[0][0].callback_data == "access:allow:group:-1009876543210"
    assert pending_kb.inline_keyboard[0][1].style == KeyboardButtonStyle.DANGER
    assert pending_kb.inline_keyboard[0][1].callback_data == "access:ignore:group:-1009876543210"
    assert pending_kb.inline_keyboard[1][0].copy_text.text == "-1009876543210"

    allowed_text = ui_panels.render_knock_card(**kwargs, verdict="allowed")
    _assert_valid_telegram_html(allowed_text)
    assert pending_text in allowed_text
    assert "✅ <b>Доступ выдан</b>" in allowed_text

    allowed_kb = ui_panels.knock_keyboard(kind="group", target_id=-1009876543210, verdict="allowed")
    _assert_callbacks_under_64_bytes(allowed_kb)
    assert len(allowed_kb.inline_keyboard) == 1
    assert allowed_kb.inline_keyboard[0][0].style == KeyboardButtonStyle.DANGER
    assert allowed_kb.inline_keyboard[0][0].callback_data == "access:revoke_knock:group:-1009876543210"
    assert allowed_kb.inline_keyboard[0][1].copy_text.text == "-1009876543210"

    for verdict in ("ignored", "revoked"):
        v_text = ui_panels.render_knock_card(**kwargs, verdict=verdict)
        _assert_valid_telegram_html(v_text)
        assert pending_text in v_text
        v_kb = ui_panels.knock_keyboard(kind="group", target_id=-1009876543210, verdict=verdict)
        _assert_callbacks_under_64_bytes(v_kb)
        assert v_kb.inline_keyboard[0][0].style == KeyboardButtonStyle.SUCCESS
        assert v_kb.inline_keyboard[0][0].callback_data == "access:allow:group:-1009876543210"
        assert v_kb.inline_keyboard[0][1].copy_text.text == "-1009876543210"

    # Private user knock with empty preview.
    user_text = ui_panels.render_knock_card(
        kind="user",
        target_id=555,
        actor_id=555,
        actor_name="Bob",
        username=None,
        chat_title=None,
        preview="",
        verdict=None,
    )
    _assert_valid_telegram_html(user_text)
    assert "Личный чат" in user_text
    assert "(без текста)" in user_text
    assert "<code>555</code>" in user_text
