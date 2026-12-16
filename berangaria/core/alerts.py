"""Throttled critical notifications for the bot owner."""

from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import time

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.constants import ParseMode
from telegram.error import BadRequest

from berangaria.analytics import store as analytics_store
from berangaria.config import ADMIN_ALERT_CHAT_ID, OWNER_USER_ID

logger = logging.getLogger(__name__)

ALERT_COOLDOWN_SECONDS = 60.0
_ALERT_HTML_MAX_LEN = 3800
_CATEGORY_MAX_LEN = 200
_BODY_MAX_LEN = 1600
_PLAIN_MAX_LEN = 3800
_alert_state: dict[str, dict[str, float | int]] = {}


def get_alert_chat_id() -> int | None:
    """Use an explicit destination when set, otherwise the owner's private ID."""
    if ADMIN_ALERT_CHAT_ID is not None:
        return ADMIN_ALERT_CHAT_ID
    return OWNER_USER_ID


def _fingerprint(category: str, message: str, error: BaseException | None) -> str:
    error_type = type(error).__name__ if error is not None else ""
    material = f"{category}\n{error_type}\n{message}".encode("utf-8", errors="replace")
    return hashlib.sha256(material).hexdigest()[:24]


def _utf16_len(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def _truncate_plain(text: str, max_units: int) -> str:
    """Truncate plain text so char count and UTF-16 code units fit ``max_units``."""
    if max_units <= 0:
        return ""
    if len(text) <= max_units and _utf16_len(text) <= max_units:
        return text
    if max_units == 1:
        return "…"
    budget = max_units - 1
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        prefix = text[:mid]
        if len(prefix) <= budget and _utf16_len(prefix) <= budget:
            low = mid
        else:
            high = mid - 1
    return f"{text[:low].rstrip()}…"


def _escape_truncated(text: str, max_units: int) -> str:
    """HTML-escape ``text`` without splitting entities, fitting within ``max_units``."""
    if max_units <= 0:
        return ""
    escaped = html.escape(text, quote=True)
    if len(escaped) <= max_units and _utf16_len(escaped) <= max_units:
        return escaped
    if max_units == 1:
        return "…"
    budget = max_units - 1
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = html.escape(text[:mid], quote=True)
        if len(candidate) <= budget and _utf16_len(candidate) <= budget:
            low = mid
        else:
            high = mid - 1
    return f"{html.escape(text[:low].rstrip(), quote=True)}…"


def _alert_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "🩺 Система",
                    callback_data="dashboard:system:7d",
                ),
                InlineKeyboardButton(
                    "⚠️ Ошибки",
                    callback_data="dashboard:errors:24h",
                ),
            ]
        ]
    )


def _format_alert_html(
    *,
    category: str,
    message: str,
    detail: str,
    suppressed: int,
) -> str:
    clean_category = " ".join(str(category).split())[:120] or "Alert"
    escaped_category = _escape_truncated(clean_category, _CATEGORY_MAX_LEN)
    header = f"⚠️ <b>[{escaped_category}]</b>"
    if suppressed > 0:
        header = f"{header} (+{suppressed} подавлено)"

    escaped_body = _escape_truncated(message, _BODY_MAX_LEN)
    parts = [header, f"<blockquote>{escaped_body}</blockquote>"]

    detail_text = detail.replace("\r\n", "\n").replace("\r", "\n").strip()
    if detail_text:
        prefix = "\n".join(parts)
        wrapper_overhead = len("\n<blockquote expandable></blockquote>")
        used = max(len(prefix), _utf16_len(prefix))
        detail_budget = _ALERT_HTML_MAX_LEN - used - wrapper_overhead
        if detail_budget > 16:
            escaped_detail = _escape_truncated(detail_text, detail_budget)
            parts.append(f"<blockquote expandable>{escaped_detail}</blockquote>")

    return "\n".join(parts)


def _format_alert_plain(
    *,
    category: str,
    message: str,
    detail: str,
    suppressed: int,
) -> str:
    clean_category = " ".join(str(category).split())[:120] or "Alert"
    header = f"⚠️ [{clean_category}]"
    if suppressed > 0:
        header = f"{header} (+{suppressed} подавлено)"
    parts = [header, message]
    extra = " ".join(detail.split()) if detail else ""
    if extra:
        parts.append(extra)
    return _truncate_plain("\n".join(parts), _PLAIN_MAX_LEN)


async def notify_owner(
    bot,
    *,
    category: str,
    message: str,
    error: BaseException | None = None,
    detail: str | None = None,
    cooldown_seconds: float | None = None,
) -> bool:
    """Persist and send a deduplicated critical alert without raising outward.

    ``message`` (plus the error type/text) is the cooldown fingerprint.
    ``detail`` is appended to the stored row and owner DM only — keep volatile
    fields such as uptime/since_update/updates there, not in ``message``.
    """
    clean_message = " ".join(str(message).split())[:1000] or "Неизвестная ошибка"
    if error is not None:
        error_text = " ".join(str(error).split())
        if error_text and error_text not in clean_message:
            clean_message = f"{clean_message}: {error_text}"[:1000]
    fingerprint = _fingerprint(category, clean_message, error)
    stored_message = clean_message
    extra = " ".join(str(detail).split()) if detail else ""
    if extra:
        stored_message = f"{clean_message} [{extra}]"[:1000]
    persisted = await asyncio.to_thread(
        analytics_store.record_alert,
        category=category,
        fingerprint=fingerprint,
        message=stored_message,
    )
    if not persisted:
        logger.error(
            "Критический алерт не записан в analytics_alerts: category=%s fingerprint=%s",
            category,
            fingerprint,
        )

    destination = get_alert_chat_id()
    if destination is None or bot is None:
        return False

    now = time.time()
    cooldown = (
        ALERT_COOLDOWN_SECONDS if cooldown_seconds is None else float(cooldown_seconds)
    )
    alert = _alert_state.setdefault(
        fingerprint,
        {"last_attempt": 0.0, "suppressed": 0},
    )
    last_attempt = float(alert["last_attempt"])
    if now - last_attempt < cooldown:
        alert["suppressed"] = int(alert["suppressed"]) + 1
        return False

    suppressed = int(alert["suppressed"])
    detail_raw = str(detail) if detail else ""
    html_text = _format_alert_html(
        category=category,
        message=clean_message,
        detail=detail_raw,
        suppressed=suppressed,
    )
    plain_text = _format_alert_plain(
        category=category,
        message=clean_message,
        detail=detail_raw,
        suppressed=suppressed,
    )
    reply_markup = _alert_keyboard()
    alert["last_attempt"] = now
    alert["suppressed"] = 0
    try:
        await asyncio.wait_for(
            bot.send_message(
                chat_id=destination,
                text=html_text,
                parse_mode=ParseMode.HTML,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                reply_markup=reply_markup,
            ),
            timeout=8.0,
        )
        return True
    except (BadRequest, TypeError) as html_exc:
        logger.warning(
            "Не удалось отправить HTML-алерт в chat_id=%s (%s); пробую plain text",
            destination,
            html_exc,
        )
        try:
            await asyncio.wait_for(
                bot.send_message(chat_id=destination, text=plain_text),
                timeout=8.0,
            )
            return True
        except Exception as fallback_exc:
            logger.error(
                "Не удалось отправить критический алерт (plain fallback) в chat_id=%s: %s",
                destination,
                fallback_exc,
            )
            return False
    except Exception as exc:
        logger.error("Не удалось отправить критический алерт в chat_id=%s: %s", destination, exc)
        return False


def reset_alert_throttle() -> None:
    """Test helper; production never needs to reset deduplication state."""
    _alert_state.clear()
