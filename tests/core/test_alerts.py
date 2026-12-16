import asyncio
import re

from telegram import InlineKeyboardMarkup, LinkPreviewOptions
from telegram.constants import ParseMode
from telegram.error import BadRequest, Conflict

from berangaria.core import alerts


class _Bot:
    def __init__(self):
        self.messages = []

    async def send_message(self, **kwargs):
        self.messages.append(kwargs)


def test_alert_defaults_to_owner_and_deduplicates(monkeypatch):
    recorded = []
    bot = _Bot()
    clock = [1000.0]
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.time, "time", lambda: clock[0])
    monkeypatch.setattr(
        alerts.analytics_store,
        "record_alert",
        lambda **kwargs: recorded.append(kwargs) or True,
    )
    alerts.reset_alert_throttle()

    assert asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))
    assert not asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))
    clock[0] += alerts.ALERT_COOLDOWN_SECONDS
    assert asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))

    assert len(recorded) == 3
    assert all("<b>" not in item["message"] and "<blockquote>" not in item["message"] for item in recorded)
    assert [item["chat_id"] for item in bot.messages] == [42, 42]
    assert bot.messages[0]["parse_mode"] == ParseMode.HTML
    assert bot.messages[0]["link_preview_options"] == LinkPreviewOptions(is_disabled=True)
    assert bot.messages[0]["text"] == "⚠️ <b>[LLM]</b>\n<blockquote>timeout</blockquote>"
    assert "<blockquote expandable>" not in bot.messages[0]["text"]
    assert "⚠️ <b>[LLM]</b> (+1 подавлено)" in bot.messages[-1]["text"]


def test_explicit_alert_chat_overrides_owner(monkeypatch):
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", -100500)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    assert asyncio.run(alerts.notify_owner(bot, category="DB", message="locked"))

    assert bot.messages[0]["chat_id"] == -100500


def test_volatile_detail_does_not_break_conflict_cooldown(monkeypatch):
    recorded = []
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(
        alerts.analytics_store,
        "record_alert",
        lambda **kwargs: recorded.append(kwargs) or True,
    )
    alerts.reset_alert_throttle()
    conflict = Conflict("terminated by other getUpdates request")

    assert asyncio.run(
        alerts.notify_owner(
            bot,
            category="Telegram Conflict",
            message="Другой getUpdates держит токен бота.",
            error=conflict,
            detail="host=grok-bot-vm pid=1 uptime=40198s since_update=7076s updates=86",
        )
    )
    assert not asyncio.run(
        alerts.notify_owner(
            bot,
            category="Telegram Conflict",
            message="Другой getUpdates держит токен бота.",
            error=conflict,
            detail="host=grok-bot-vm pid=1 uptime=40202s since_update=7081s updates=86",
        )
    )

    assert len(bot.messages) == 1
    sent_text = bot.messages[0]["text"]
    assert sent_text.startswith("⚠️ <b>[Telegram Conflict]</b>\n<blockquote>")
    assert (
        "<blockquote expandable>"
        "host=grok-bot-vm pid=1 uptime=40198s since_update=7076s updates=86"
        "</blockquote>"
    ) in sent_text
    assert recorded[0]["fingerprint"] == recorded[1]["fingerprint"]
    assert "uptime=40202s" in recorded[1]["message"]
    assert "<blockquote>" not in recorded[0]["message"]


def test_notify_owner_logs_when_analytics_record_fails(monkeypatch, caplog):
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: False)
    alerts.reset_alert_throttle()

    with caplog.at_level("ERROR"):
        assert asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))

    assert "analytics_alerts" in caplog.text
    assert len(bot.messages) == 1


def test_alert_escapes_html_special_characters_and_keeps_analytics_plain(monkeypatch):
    recorded = []
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(
        alerts.analytics_store,
        "record_alert",
        lambda **kwargs: recorded.append(kwargs) or True,
    )
    alerts.reset_alert_throttle()

    ok = asyncio.run(
        alerts.notify_owner(
            bot,
            category="<LLM & Bot>",
            message="bad <tag> & boom",
            error=ValueError("a < b & c > d"),
            detail="ctx=<raw>&x=1>0",
        )
    )

    assert ok
    sent = bot.messages[0]
    assert sent["parse_mode"] == ParseMode.HTML
    assert "⚠️ <b>[&lt;LLM &amp; Bot&gt;]</b>" in sent["text"]
    assert "<blockquote>bad &lt;tag&gt; &amp; boom: a &lt; b &amp; c &gt; d</blockquote>" in sent["text"]
    assert "<blockquote expandable>ctx=&lt;raw&gt;&amp;x=1&gt;0</blockquote>" in sent["text"]
    assert "<LLM" not in sent["text"]
    assert "<tag>" not in sent["text"]
    assert "<raw>" not in sent["text"]

    assert len(recorded) == 1
    assert recorded[0]["category"] == "<LLM & Bot>"
    assert "bad <tag> & boom" in recorded[0]["message"]
    assert "ctx=<raw>&x=1>0" in recorded[0]["message"]
    assert "&lt;" not in recorded[0]["message"]
    assert "<blockquote>" not in recorded[0]["message"]


def test_alert_attaches_dashboard_deep_link_keyboard_and_disables_link_preview(monkeypatch):
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    assert asyncio.run(alerts.notify_owner(bot, category="LLM", message="https://example.com failed"))

    sent = bot.messages[0]
    assert sent["parse_mode"] == ParseMode.HTML
    assert sent["link_preview_options"] == LinkPreviewOptions(is_disabled=True)
    markup = sent["reply_markup"]
    assert isinstance(markup, InlineKeyboardMarkup)
    buttons = [(btn.text, btn.callback_data) for row in markup.inline_keyboard for btn in row]
    assert buttons == [
        ("🩺 Система", "dashboard:system:7d"),
        ("⚠️ Ошибки", "dashboard:errors:24h"),
    ]


def test_alert_truncates_huge_detail_under_telegram_limit_without_breaking_entities(monkeypatch):
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    huge_detail = "<tag>&" * 2000
    assert asyncio.run(
        alerts.notify_owner(
            bot,
            category="LLM",
            message="overflow test",
            detail=huge_detail,
        )
    )

    sent_text = bot.messages[0]["text"]
    assert len(sent_text) < 4096
    assert len(sent_text.encode("utf-16-le")) // 2 < 4096
    assert "<blockquote expandable>" in sent_text
    assert sent_text.endswith("…</blockquote>")
    assert re.findall(r"&(?!(?:lt|gt|amp|quot|#x27);)", sent_text) == []


def test_alert_falls_back_to_plain_text_on_bad_request(monkeypatch, caplog):
    calls = []

    class _HtmlRejectingBot:
        async def send_message(self, **kwargs):
            calls.append(kwargs)
            if kwargs.get("parse_mode") == ParseMode.HTML:
                raise BadRequest("Can't parse entities")

    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    with caplog.at_level("WARNING"):
        ok = asyncio.run(
            alerts.notify_owner(
                _HtmlRejectingBot(),
                category="LLM",
                message="bad <payload>",
                detail="host=vm pid=7",
            )
        )

    assert ok
    assert len(calls) == 2
    assert calls[0]["parse_mode"] == ParseMode.HTML
    assert set(calls[1].keys()) == {"chat_id", "text"}
    assert calls[1]["chat_id"] == 42
    assert "LLM" in calls[1]["text"]
    assert "bad <payload>" in calls[1]["text"]
    assert "host=vm pid=7" in calls[1]["text"]
    assert "<b>" not in calls[1]["text"]
    assert "<blockquote>" not in calls[1]["text"]
    assert "plain text" in caplog.text


def test_alert_falls_back_to_plain_text_when_bot_rejects_extra_kwargs(monkeypatch):
    delivered = []

    class _LegacyBot:
        async def send_message(self, *, chat_id, text):
            delivered.append({"chat_id": chat_id, "text": text})

    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    ok = asyncio.run(
        alerts.notify_owner(
            _LegacyBot(),
            category="DB",
            message="disk full",
            detail="free=0MB",
        )
    )

    assert ok
    assert len(delivered) == 1
    assert delivered[0]["chat_id"] == 42
    assert "DB" in delivered[0]["text"]
    assert "disk full" in delivered[0]["text"]
    assert "free=0MB" in delivered[0]["text"]
    assert "<blockquote>" not in delivered[0]["text"]


def test_alert_returns_false_when_html_and_plain_fallback_both_fail(monkeypatch, caplog):
    class _BrokenBot:
        async def send_message(self, **kwargs):
            if kwargs.get("parse_mode") == ParseMode.HTML:
                raise BadRequest("Can't parse entities")
            raise RuntimeError("telegram unreachable")

    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    with caplog.at_level("ERROR"):
        ok = asyncio.run(alerts.notify_owner(_BrokenBot(), category="LLM", message="timeout"))

    assert not ok
    assert "plain fallback" in caplog.text


def test_reset_alert_throttle_clears_dedup_state(monkeypatch):
    bot = _Bot()
    monkeypatch.setattr(alerts, "ADMIN_ALERT_CHAT_ID", None)
    monkeypatch.setattr(alerts, "OWNER_USER_ID", 42)
    monkeypatch.setattr(alerts.analytics_store, "record_alert", lambda **kwargs: True)
    alerts.reset_alert_throttle()

    assert asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))
    assert not asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))

    alerts.reset_alert_throttle()

    assert asyncio.run(alerts.notify_owner(bot, category="LLM", message="timeout"))
    assert len(bot.messages) == 2
    assert "подавлено" not in bot.messages[-1]["text"]

