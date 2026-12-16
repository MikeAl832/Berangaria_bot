"""Owner commands for dynamically learning Telegram stickers (`/steal`, `/addpack`)."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import secrets
import time
from typing import Any
from urllib.parse import urlsplit

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Update,
)
from telegram.constants import KeyboardButtonStyle, ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from berangaria.config import OWNER_USER_ID
from berangaria.core import state
from berangaria.core.utils import download_media_as_base64
from berangaria.media import vision
from berangaria.stickers import store as stickers_store

logger = logging.getLogger(__name__)

_OWNER_ONLY_DM_TEXT = "⛔ Команда доступна только владельцу."
_STEAL_USAGE_TEXT = "Ответь этой командой на стикер, который нужно добавить в базу."
_ADDPACK_USAGE_TEXT = (
    "Укажи имя стикерпака или ссылку:\n"
    "/addpack <pack_name> или /addpack https://t.me/addstickers/<pack_name>"
)

_PACK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]{0,63}$")
_ALLOWED_PACK_HOSTS = frozenset(
    {"t.me", "www.t.me", "telegram.me", "www.telegram.me", "telegram.dog"}
)

_CANCEL_CALLBACK_PREFIX = "addpack:cancel:"
_CALLBACK_DATA_MAX_BYTES = 64
_PROGRESS_BAR_WIDTH = 10
_NO_LINK_PREVIEW = LinkPreviewOptions(is_disabled=True)

# Configurable for tests (e.g. monkeypatch to 0.0).
_ADDPACK_THROTTLE_SECONDS: float = 0.8
_ADDPACK_MAX_STICKERS: int = 120
_PROGRESS_EDIT_EVERY_STICKERS: int = 4
_PROGRESS_EDIT_INTERVAL_SECONDS: float = 2.0

# Keep strong references to background import tasks (RUF006), track active runs
# by lowercased pack name for deduplication & cancellation, and map short cancel
# tokens when `addpack:cancel:{pack_name}` would exceed Telegram's 64-byte limit.
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()
_ACTIVE_PACK_IMPORTS: set[str] = set()
_ACTIVE_PACK_TASKS: dict[str, asyncio.Task[None]] = {}
_CANCEL_TOKENS: dict[str, str] = {}
_STARTED_PACK_IMPORTS: set[str] = set()


def _esc(value: Any) -> str:
    """Escape untrusted text for Telegram HTML parse mode."""
    return html.escape(str(value or ""), quote=True)


def _truncate_snippet(text: str, max_chars: int = 180) -> str:
    """Collapse whitespace and trim long strings before HTML escaping."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 1].rstrip()}…"


def _render_progress_bar(
    done: int,
    total: int,
    *,
    width: int = _PROGRESS_BAR_WIDTH,
) -> str:
    """Render a compact 10-cell Telegram monospace progress bar."""
    if total <= 0:
        filled = 0
    else:
        clamped = max(0, min(done, total))
        filled = max(0, min(width, round((clamped / total) * width)))
    return f"[{'▰' * filled}{'▱' * (width - filled)}] {done}/{total}"


def _make_cancel_callback_data(pack_name: str, pack_key: str) -> tuple[str, str | None]:
    """Build callback_data guaranteed to fit within Telegram's 64-byte UTF-8 cap."""
    direct = f"{_CANCEL_CALLBACK_PREFIX}{pack_name}"
    if len(direct.encode("utf-8")) <= _CALLBACK_DATA_MAX_BYTES:
        return direct, None
    # Token contains '-', which cannot appear in valid Telegram pack names.
    token = f"t-{secrets.token_hex(6)}"
    while token in _CANCEL_TOKENS:
        token = f"t-{secrets.token_hex(6)}"
    _CANCEL_TOKENS[token] = pack_key
    return f"{_CANCEL_CALLBACK_PREFIX}{token}", token


def _build_cancel_markup(callback_data: str) -> InlineKeyboardMarkup:
    """Build inline red Cancel button attached to an active /addpack status card."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "⏹ Отменить",
                    callback_data=callback_data,
                    style=KeyboardButtonStyle.DANGER,
                )
            ]
        ]
    )


def _render_steal_card_html(
    record: dict[str, Any],
    *,
    total_learned: int,
    qdrant_ok: bool,
) -> str:
    """Render the completed /steal HTML sticker card with full escaping."""
    emoji = str(record.get("emoji") or "").strip()
    emotion = str(record.get("emotion") or "").strip() or "без эмоции"
    text_on = str(record.get("text_on_sticker") or "").strip()
    description = str(record.get("description") or "").strip()
    set_name = str(record.get("set_name") or "").strip()

    body_lines: list[str] = []
    if emoji:
        body_lines.append(
            f"{_esc(_truncate_snippet(emoji, 64))} <b>Эмоция:</b> {_esc(_truncate_snippet(emotion, 100))}"
        )
    else:
        body_lines.append(f"<b>Эмоция:</b> {_esc(_truncate_snippet(emotion, 100))}")

    if text_on:
        body_lines.append(f"<b>Текст:</b> «{_esc(_truncate_snippet(text_on, 160))}»")
    if description:
        body_lines.append(
            f"<b>Описание:</b> {_esc(_truncate_snippet(description, 200))}"
        )
    if set_name:
        body_lines.append(f"<b>Пак:</b> <code>{_esc(set_name)}</code>")
    body_lines.append(f"Всего добавлено: {total_learned}")

    if qdrant_ok:
        header = "✅ <b>Стикер добавлен в базу</b>"
        footer = ""
    else:
        header = "⚠️ <b>Стикер сохранён в БД</b>"
        footer = (
            "\n<i>Индексация в Qdrant не удалась — "
            "подтянется при следующем запуске.</i>"
        )

    return f"{header}\n<blockquote>" + "\n".join(body_lines) + f"</blockquote>{footer}"


def _render_addpack_initial_html(pack_name: str) -> str:
    return (
        f"📦 <b>Импорт стикерпака</b> <code>{_esc(pack_name)}</code>\n"
        "<blockquote>Подключаюсь к Telegram...</blockquote>"
    )


def _render_addpack_progress_html(
    pack_name: str,
    *,
    processed: int,
    total: int,
    added: int,
    skipped: int,
    failed: int,
) -> str:
    bar = _render_progress_bar(processed, total)
    return (
        f"📦 <b>Импорт стикерпака</b> <code>{_esc(pack_name)}</code>\n"
        f"<blockquote><code>{bar}</code> · ✅ {added} · ⏭ {skipped} · ❌ {failed}</blockquote>"
    )


def _render_addpack_done_html(
    pack_name: str,
    *,
    processed: int,
    total: int,
    added: int,
    skipped: int,
    failed: int,
    total_learned: int,
    truncated: bool,
    all_count: int,
    qdrant_failed: bool,
) -> str:
    bar = _render_progress_bar(processed, total)
    lines = [
        f"<code>{bar}</code>",
        f"✅ Добавлено: <b>{added}</b> · ⏭ Пропущено: <b>{skipped}</b> · ❌ Ошибок: <b>{failed}</b>",
        f"Всего выученных стикеров: <b>{total_learned}</b>",
    ]
    if truncated:
        lines.append(
            f"<i>Обработаны первые {_ADDPACK_MAX_STICKERS} из {all_count} стикеров.</i>"
        )
    if qdrant_failed:
        lines.append(
            "⚠️ <i>Индексация в Qdrant не удалась — "
            "стикеры сохранены в БД и подтянутся при следующем запуске.</i>"
        )
    return (
        f"✅ <b>Стикерпак</b> <code>{_esc(pack_name)}</code> <b>обработан</b>\n"
        "<blockquote>" + "\n".join(lines) + "</blockquote>"
    )


def _render_addpack_cancelled_html(
    pack_name: str,
    *,
    processed: int = 0,
    total: int = 0,
    added: int = 0,
    skipped: int = 0,
    failed: int = 0,
    total_learned: int | None = None,
    qdrant_note: str = "",
) -> str:
    lines: list[str] = []
    if total > 0:
        lines.append(f"<code>{_render_progress_bar(processed, total)}</code>")
    lines.append(
        f"✅ Сохранено: <b>{added}</b> · ⏭ Пропущено: <b>{skipped}</b> · ❌ Ошибок: <b>{failed}</b>"
    )
    if total_learned is not None:
        lines.append(f"Всего выученных стикеров: <b>{total_learned}</b>")
    if qdrant_note:
        lines.append(qdrant_note)
    return (
        f"⏹ <b>Импорт отменён</b> · <code>{_esc(pack_name)}</code>\n"
        "<blockquote>" + "\n".join(lines) + "</blockquote>"
    )


async def _authorize_owner(update: Update) -> bool:
    """Allow only the authenticated owner (in both DM and groups).

    Non-owner humans receive a brief refusal in private chat and are silently
    ignored in groups. Stranger bots are always ignored silently.
    """
    message = update.message
    user = update.effective_user
    chat = update.effective_chat
    if message is None or user is None or chat is None:
        return False
    if getattr(user, "is_bot", False):
        return False
    if OWNER_USER_ID is None or user.id != OWNER_USER_ID:
        if chat.type == "private":
            await message.reply_text(_OWNER_ONLY_DM_TEXT)
        return False
    return True


def _resolve_sticker_visual(sticker: Any) -> tuple[str, int | None] | None:
    """Return ``(download_file_id, file_size)`` for a sticker image preview.

    Static WebP stickers use ``sticker.file_id`` directly; animated (``.tgs``)
    and video (``.webm``) stickers use ``sticker.thumbnail.file_id``.
    """
    is_animated = bool(getattr(sticker, "is_animated", False))
    is_video = bool(getattr(sticker, "is_video", False))
    if is_animated or is_video:
        thumb = getattr(sticker, "thumbnail", None)
        thumb_file_id = (
            str(getattr(thumb, "file_id", "") or "").strip()
            if thumb is not None
            else ""
        )
        if not thumb_file_id:
            return None
        return thumb_file_id, getattr(thumb, "file_size", None)

    file_id = str(getattr(sticker, "file_id", "") or "").strip()
    if not file_id:
        return None
    return file_id, getattr(sticker, "file_size", None)


def _parse_pack_name(raw_arg: str | None) -> str | None:
    """Parse a Telegram sticker pack short name from raw name or addstickers URL."""
    raw = (raw_arg or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return None

    candidate = raw
    if "://" in raw or "/" in raw or "." in raw:
        normalized_url = raw if "://" in raw else f"https://{raw}"
        parsed = urlsplit(normalized_url)
        host = (parsed.hostname or "").lower()
        if host not in _ALLOWED_PACK_HOSTS or parsed.username or parsed.password:
            return None
        segments = [seg for seg in parsed.path.split("/") if seg]
        if len(segments) != 2 or segments[0].lower() != "addstickers":
            return None
        candidate = segments[1]

    if not _PACK_NAME_RE.fullmatch(candidate):
        return None
    return candidate


async def _safe_edit_html(
    message: Any,
    text: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Best-effort HTML status message update without raising from background tasks."""
    if message is None:
        return
    try:
        await message.edit_text(
            text,
            parse_mode=ParseMode.HTML,
            link_preview_options=_NO_LINK_PREVIEW,
            reply_markup=reply_markup,
        )
    except BadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return
        logger.warning("Не удалось обновить статус-сообщение стикерпака: %s", exc)
    except Exception as exc:
        logger.warning("Не удалось обновить статус-сообщение стикерпака: %s", exc)


async def steal_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner command: caption, persist, and index the replied-to sticker."""
    if not await _authorize_owner(update):
        return

    message = update.message
    user = update.effective_user
    if message is None or user is None:
        return

    reply_to = getattr(message, "reply_to_message", None)
    sticker = getattr(reply_to, "sticker", None) if reply_to is not None else None
    if sticker is None:
        await message.reply_text(_STEAL_USAGE_TEXT)
        return

    file_id = str(getattr(sticker, "file_id", "") or "").strip()
    file_unique_id = str(getattr(sticker, "file_unique_id", "") or "").strip()
    if not file_id or not file_unique_id:
        await message.reply_text("⚠️ Не удалось прочитать идентификаторы стикера.")
        return

    visual = _resolve_sticker_visual(sticker)
    if visual is None:
        await message.reply_text(
            "⚠️ У этого анимированного/видео-стикера нет превью — не могу его разобрать."
        )
        return

    status_msg = await message.reply_text(
        "⏳ <b>Разбираю стикер...</b>",
        parse_mode=ParseMode.HTML,
        link_preview_options=_NO_LINK_PREVIEW,
    )

    download_file_id, download_file_size = visual
    try:
        image_bytes, mime_type = await download_media_as_base64(
            download_file_id,
            context,
            return_bytes=True,
            file_size=download_file_size,
        )
    except Exception as exc:
        logger.warning("Ошибка скачивания стикера (%s) для /steal: %s", file_unique_id, exc)
        await _safe_edit_html(
            status_msg,
            "⚠️ <b>Не удалось скачать стикер из Telegram.</b>",
        )
        return

    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        await _safe_edit_html(
            status_msg,
            "⚠️ <b>Telegram вернул пустой файл стикера.</b>",
        )
        return

    emoji = str(getattr(sticker, "emoji", "") or "")
    set_name = str(getattr(sticker, "set_name", "") or "")
    try:
        caption_data = await vision.caption_sticker_for_index(
            bytes(image_bytes),
            mime_type=mime_type,
            emoji=emoji,
            set_name=set_name,
        )
    except Exception as exc:
        logger.error("Ошибка описания стикера (%s) в Gemini: %s", file_unique_id, exc)
        caption_data = None

    if caption_data is None:
        await _safe_edit_html(
            status_msg,
            "⚠️ <b>Не удалось описать стикер через Gemini</b> — попробуй позже.",
        )
        return

    try:
        record = stickers_store.build_learned_sticker_record(
            file_id=file_id,
            file_unique_id=file_unique_id,
            set_name=set_name,
            emoji=emoji,
            caption_data=caption_data,
        )
    except ValueError as exc:
        logger.warning("Некорректная запись стикера (%s): %s", file_unique_id, exc)
        await _safe_edit_html(
            status_msg,
            "⚠️ <b>Не удалось собрать карточку стикера.</b>",
        )
        return

    saved = await asyncio.to_thread(
        state.upsert_learned_sticker,
        record,
        added_by=user.id,
    )
    if not saved:
        await _safe_edit_html(
            status_msg,
            "⚠️ <b>Не удалось сохранить стикер в БД.</b>",
        )
        return

    qdrant_ok = True
    try:
        await asyncio.to_thread(stickers_store.upsert_stickers, [record])
    except Exception as exc:
        qdrant_ok = False
        logger.error("Ошибка индексации стикера (%s) в Qdrant: %s", file_unique_id, exc)

    total_learned = await asyncio.to_thread(state.count_learned_stickers)
    await _safe_edit_html(
        status_msg,
        _render_steal_card_html(
            record,
            total_learned=total_learned,
            qdrant_ok=qdrant_ok,
        ),
    )


async def _import_sticker_pack(
    *,
    pack_name: str,
    pack_key: str,
    added_by: int,
    context: ContextTypes.DEFAULT_TYPE,
    status_msg: Any,
    cancel_markup: InlineKeyboardMarkup,
    cancel_token: str | None = None,
) -> None:
    """Background worker that fetches, captions, persists, and indexes a sticker pack."""
    total = 0
    processed = 0
    added = 0
    skipped = 0
    failed = 0
    new_records: list[dict[str, Any]] = []
    qdrant_upserted = False

    _STARTED_PACK_IMPORTS.add(pack_key)
    try:
        try:
            sticker_set = await context.bot.get_sticker_set(pack_name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Не удалось получить стикерпак '%s': %s", pack_name, exc)
            await _safe_edit_html(
                status_msg,
                (
                    f"❌ <b>Не удалось загрузить стикерпак</b> <code>{_esc(pack_name)}</code>\n"
                    "<blockquote>Проверь имя набора и попробуй снова.</blockquote>"
                ),
                reply_markup=None,
            )
            return

        all_stickers = list(getattr(sticker_set, "stickers", None) or ())
        if not all_stickers:
            await _safe_edit_html(
                status_msg,
                f"📦 <b>Стикерпак</b> <code>{_esc(pack_name)}</code> <b>пуст.</b>",
                reply_markup=None,
            )
            return

        truncated = len(all_stickers) > _ADDPACK_MAX_STICKERS
        stickers_to_process = all_stickers[:_ADDPACK_MAX_STICKERS]
        total = len(stickers_to_process)

        existing_records = await asyncio.to_thread(state.list_learned_stickers)
        known_unique_ids = {
            str(rec.get("file_unique_id") or "").strip()
            for rec in existing_records
            if isinstance(rec, dict) and str(rec.get("file_unique_id") or "").strip()
        }

        caption_calls = 0
        seen_in_pack: set[str] = set()
        progress_step = max(1, _PROGRESS_EDIT_EVERY_STICKERS)
        last_edit_processed = 0
        last_edit_at = time.monotonic()

        for sticker in stickers_to_process:
            file_id = str(getattr(sticker, "file_id", "") or "").strip()
            unique_id = str(getattr(sticker, "file_unique_id", "") or "").strip()

            if not file_id or not unique_id:
                failed += 1
            elif unique_id in known_unique_ids or unique_id in seen_in_pack:
                skipped += 1
            else:
                seen_in_pack.add(unique_id)
                visual = _resolve_sticker_visual(sticker)
                if visual is None:
                    failed += 1
                else:
                    if caption_calls > 0 and _ADDPACK_THROTTLE_SECONDS > 0:
                        await asyncio.sleep(_ADDPACK_THROTTLE_SECONDS)

                    download_file_id, download_file_size = visual
                    try:
                        image_bytes, mime_type = await download_media_as_base64(
                            download_file_id,
                            context,
                            return_bytes=True,
                            file_size=download_file_size,
                        )
                        if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
                            failed += 1
                        else:
                            caption_calls += 1
                            emoji = str(getattr(sticker, "emoji", "") or "")
                            sticker_set_name = str(
                                getattr(sticker, "set_name", "") or pack_name
                            )
                            caption_data = await vision.caption_sticker_for_index(
                                bytes(image_bytes),
                                mime_type=mime_type,
                                emoji=emoji,
                                set_name=sticker_set_name,
                            )
                            if caption_data is None:
                                failed += 1
                            else:
                                record = stickers_store.build_learned_sticker_record(
                                    file_id=file_id,
                                    file_unique_id=unique_id,
                                    set_name=sticker_set_name,
                                    emoji=emoji,
                                    caption_data=caption_data,
                                )
                                saved = await asyncio.to_thread(
                                    state.upsert_learned_sticker,
                                    record,
                                    added_by=added_by,
                                )
                                if not saved:
                                    failed += 1
                                else:
                                    new_records.append(record)
                                    known_unique_ids.add(unique_id)
                                    added += 1
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Ошибка обработки стикера '%s' из пака '%s': %s",
                            unique_id,
                            pack_name,
                            exc,
                        )
                        failed += 1

            processed += 1
            now_mono = time.monotonic()
            if (
                processed - last_edit_processed >= progress_step
                and now_mono - last_edit_at >= _PROGRESS_EDIT_INTERVAL_SECONDS
            ):
                await _safe_edit_html(
                    status_msg,
                    _render_addpack_progress_html(
                        pack_name,
                        processed=processed,
                        total=total,
                        added=added,
                        skipped=skipped,
                        failed=failed,
                    ),
                    reply_markup=cancel_markup,
                )
                last_edit_processed = processed
                last_edit_at = now_mono

        qdrant_failed = False
        if new_records:
            try:
                await asyncio.to_thread(stickers_store.upsert_stickers, new_records)
                qdrant_upserted = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                qdrant_failed = True
                logger.error(
                    "Ошибка пакетной индексации стикерпака '%s' в Qdrant: %s",
                    pack_name,
                    exc,
                )

        total_learned = await asyncio.to_thread(state.count_learned_stickers)
        await _safe_edit_html(
            status_msg,
            _render_addpack_done_html(
                pack_name,
                processed=processed,
                total=total,
                added=added,
                skipped=skipped,
                failed=failed,
                total_learned=total_learned,
                truncated=truncated,
                all_count=len(all_stickers),
                qdrant_failed=qdrant_failed,
            ),
            reply_markup=None,
        )
    except asyncio.CancelledError:
        qdrant_note = ""
        if new_records and not qdrant_upserted:
            try:
                await asyncio.to_thread(
                    stickers_store.upsert_stickers,
                    list(new_records),
                )
                qdrant_upserted = True
            except Exception as exc:
                logger.warning(
                    "Не удалось доиндексировать %d стикеров пака '%s' в Qdrant при отмене: %s",
                    len(new_records),
                    pack_name,
                    exc,
                )
                qdrant_note = (
                    "⚠️ <i>Индексация в Qdrant не завершена — "
                    "сохранённые стикеры подтянутся при следующем запуске.</i>"
                )
        total_learned_cancelled: int | None = None
        try:
            total_learned_cancelled = await asyncio.to_thread(
                state.count_learned_stickers
            )
        except Exception as exc:
            logger.warning(
                "Не удалось посчитать стикеры в БД при отмене '%s': %s",
                pack_name,
                exc,
            )
        await _safe_edit_html(
            status_msg,
            _render_addpack_cancelled_html(
                pack_name,
                processed=processed,
                total=total,
                added=added,
                skipped=skipped,
                failed=failed,
                total_learned=total_learned_cancelled,
                qdrant_note=qdrant_note,
            ),
            reply_markup=None,
        )
        raise
    except Exception as exc:
        logger.exception("Непредвиденная ошибка импорта стикерпака '%s': %s", pack_name, exc)
        await _safe_edit_html(
            status_msg,
            (
                f"❌ <b>Ошибка при загрузке стикерпака</b> <code>{_esc(pack_name)}</code>\n"
                "<blockquote>Попробуй повторить позже.</blockquote>"
            ),
            reply_markup=None,
        )
    finally:
        current_task = asyncio.current_task()
        if _ACTIVE_PACK_TASKS.get(pack_key) is current_task:
            _ACTIVE_PACK_TASKS.pop(pack_key, None)
        _ACTIVE_PACK_IMPORTS.discard(pack_key)
        _STARTED_PACK_IMPORTS.discard(pack_key)
        if cancel_token is not None:
            _CANCEL_TOKENS.pop(cancel_token, None)


async def addpack_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner command: asynchronously import and index a Telegram sticker pack."""
    if not await _authorize_owner(update):
        return

    message = update.message
    user = update.effective_user
    if message is None or user is None:
        return

    args = getattr(context, "args", None) or []
    pack_name = _parse_pack_name(args[0]) if args else None
    if pack_name is None:
        await message.reply_text(_ADDPACK_USAGE_TEXT)
        return

    pack_key = pack_name.lower()
    if pack_key in _ACTIVE_PACK_IMPORTS:
        await message.reply_text(
            f"⏳ Стикерпак <code>{_esc(pack_name)}</code> уже загружается.",
            parse_mode=ParseMode.HTML,
            link_preview_options=_NO_LINK_PREVIEW,
        )
        return

    _ACTIVE_PACK_IMPORTS.add(pack_key)
    cancel_token: str | None = None
    try:
        callback_data, cancel_token = _make_cancel_callback_data(pack_name, pack_key)
        cancel_markup = _build_cancel_markup(callback_data)
        status_msg = await message.reply_text(
            _render_addpack_initial_html(pack_name),
            parse_mode=ParseMode.HTML,
            link_preview_options=_NO_LINK_PREVIEW,
            reply_markup=cancel_markup,
        )
        task = asyncio.create_task(
            _import_sticker_pack(
                pack_name=pack_name,
                pack_key=pack_key,
                added_by=user.id,
                context=context,
                status_msg=status_msg,
                cancel_markup=cancel_markup,
                cancel_token=cancel_token,
            )
        )
        _ACTIVE_PACK_TASKS[pack_key] = task
        _BACKGROUND_TASKS.add(task)

        def _on_pack_task_done(done_task: asyncio.Task[None]) -> None:
            _BACKGROUND_TASKS.discard(done_task)
            if _ACTIVE_PACK_TASKS.get(pack_key) is done_task:
                _ACTIVE_PACK_TASKS.pop(pack_key, None)
                _ACTIVE_PACK_IMPORTS.discard(pack_key)
                _STARTED_PACK_IMPORTS.discard(pack_key)
            if cancel_token is not None:
                _CANCEL_TOKENS.pop(cancel_token, None)

        task.add_done_callback(_on_pack_task_done)
    except Exception:
        _ACTIVE_PACK_IMPORTS.discard(pack_key)
        _ACTIVE_PACK_TASKS.pop(pack_key, None)
        _STARTED_PACK_IMPORTS.discard(pack_key)
        if cancel_token is not None:
            _CANCEL_TOKENS.pop(cancel_token, None)
        raise


async def addpack_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle inline cancel button presses (`addpack:cancel:<pack_or_token>`)."""
    query = getattr(update, "callback_query", None)
    if query is None:
        return

    from_user = getattr(query, "from_user", None)
    user_id = getattr(from_user, "id", None)
    if (
        OWNER_USER_ID is None
        or from_user is None
        or getattr(from_user, "is_bot", False)
        or user_id != OWNER_USER_ID
    ):
        await query.answer("Только для владельца.", show_alert=True)
        return

    raw_data = str(getattr(query, "data", "") or "")
    if not raw_data.startswith(_CANCEL_CALLBACK_PREFIX):
        await query.answer("Некорректные данные.", show_alert=True)
        return

    target = raw_data[len(_CANCEL_CALLBACK_PREFIX) :].strip()
    if not target:
        await query.answer("Некорректные данные.", show_alert=True)
        return

    pack_key = _CANCEL_TOKENS.get(target)
    if pack_key is None:
        pack_key = target.lower()

    task = _ACTIVE_PACK_TASKS.get(pack_key)
    if task is None or task.done():
        await query.answer("Импорт уже завершён.")
        return

    was_started = pack_key in _STARTED_PACK_IMPORTS
    already_cancelling = bool(task.cancelling())
    if not already_cancelling:
        task.cancel()
    await query.answer("Отменяю импорт...")

    if not was_started and not already_cancelling:
        display_name = pack_key if target in _CANCEL_TOKENS else target
        await _safe_edit_html(
            getattr(query, "message", None),
            _render_addpack_cancelled_html(display_name),
            reply_markup=None,
        )
