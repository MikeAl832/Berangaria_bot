"""Reusable Telegram HTML formatting and Bot API 10.0 inline-button helpers."""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from typing import Any

from telegram import CopyTextButton, InlineKeyboardButton, LinkPreviewOptions
from telegram.constants import KeyboardButtonStyle, ParseMode

HTML_SEND_KWARGS: dict[str, Any] = {
    "parse_mode": ParseMode.HTML,
    "link_preview_options": LinkPreviewOptions(is_disabled=True),
}


def esc(text: object) -> str:
    """Escape arbitrary text for safe interpolation into Telegram HTML."""
    return html.escape(str(text), quote=True)


def code(val: object) -> str:
    """Wrap an escaped value in a Telegram inline ``<code>`` span."""
    return f"<code>{esc(val)}</code>"


def pre(text: object) -> str:
    """Wrap escaped preformatted text in a Telegram ``<pre>`` block."""
    return f"<pre>{esc(text)}</pre>"


def bar(
    ratio: float,
    width: int = 10,
    filled: str = "▰",
    empty: str = "▱",
) -> str:
    """Render a clamped ``[0.0, 1.0]`` progress bar of ``width`` cells."""
    cells = max(0, int(width))
    if cells == 0:
        return ""
    try:
        numeric = float(ratio)
    except (TypeError, ValueError):
        numeric = 0.0
    if math.isnan(numeric):
        clamped = 0.0
    elif math.isinf(numeric):
        clamped = 1.0 if numeric > 0 else 0.0
    else:
        clamped = min(1.0, max(0.0, numeric))
    filled_count = min(cells, max(0, round(clamped * cells)))
    return (filled * filled_count) + (empty * (cells - filled_count))


def blockquote(lines: Sequence[str], *, expandable: bool = False) -> str:
    """Render pre-formatted HTML ``lines`` inside a Telegram blockquote."""
    body = "\n".join(str(line) for line in lines)
    open_tag = "<blockquote expandable>" if expandable else "<blockquote>"
    return f"{open_tag}{body}</blockquote>"


def card(
    title: str,
    lines: Sequence[str],
    *,
    expandable: bool = False,
) -> str:
    """Render a bold section header followed by a Telegram HTML blockquote.

    ``title`` and ``lines`` are pre-formatted HTML strings; callers must pass
    untrusted user/system text through :func:`esc` before calling this helper.
    """
    return f"<b>{title}</b>\n{blockquote(lines, expandable=expandable)}"


def user_link(user_id: int, name: str) -> str:
    """Render a Telegram HTML deep-link mention for ``user_id``."""
    return f'<a href="tg://user?id={int(user_id)}">{esc(name)}</a>'


def btn(
    text: str,
    callback_data: str,
    *,
    style: str | None = None,
) -> InlineKeyboardButton:
    """Build an inline callback button, setting ``style`` only when provided."""
    if style is not None:
        return InlineKeyboardButton(
            text=text,
            callback_data=callback_data,
            style=style,
        )
    return InlineKeyboardButton(text=text, callback_data=callback_data)


def btn_primary(text: str, callback_data: str) -> InlineKeyboardButton:
    """Build a ``PRIMARY`` styled inline callback button."""
    return btn(text, callback_data, style=KeyboardButtonStyle.PRIMARY)


def btn_success(text: str, callback_data: str) -> InlineKeyboardButton:
    """Build a ``SUCCESS`` styled inline callback button."""
    return btn(text, callback_data, style=KeyboardButtonStyle.SUCCESS)


def btn_danger(text: str, callback_data: str) -> InlineKeyboardButton:
    """Build a ``DANGER`` styled inline callback button."""
    return btn(text, callback_data, style=KeyboardButtonStyle.DANGER)


def btn_copy(text: str, copy_text: str) -> InlineKeyboardButton:
    """Build a Bot API ``CopyTextButton`` inline button (truncated to 256 chars)."""
    return InlineKeyboardButton(
        text=text,
        copy_text=CopyTextButton(text=str(copy_text)[:256]),
    )
