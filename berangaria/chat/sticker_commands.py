"""Owner commands for dynamically learning Telegram stickers (`/steal`, `/addpack`)."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any
from urllib.parse import urlsplit

from telegram import Update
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

# Configurable for tests (e.g. monkeypatch to 0.0).
_ADDPACK_THROTTLE_SECONDS: float = 0.8
_ADDPACK_MAX_STICKERS: int = 120

# Keep strong references to background import tasks (RUF006) and deduplicate
# concurrent /addpack runs for the same pack name.
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()
_ACTIVE_PACK_IMPORTS: set[str] = set()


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


async def _safe_edit_text(message: Any, text: str) -> None:
    """Best-effort status message update without raising from background tasks."""
    if message is None:
        return
    try:
        await message.edit_text(text)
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
        await message.reply_text("⚠️ Не удалось скачать стикер из Telegram.")
        return

    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        await message.reply_text("⚠️ Telegram вернул пустой файл стикера.")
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
        await message.reply_text(
            "⚠️ Не удалось описать стикер через Gemini — попробуй позже."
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
        await message.reply_text("⚠️ Не удалось собрать карточку стикера.")
        return

    saved = await asyncio.to_thread(
        state.upsert_learned_sticker,
        record,
        added_by=user.id,
    )
    if not saved:
        await message.reply_text("⚠️ Не удалось сохранить стикер в БД.")
        return

    qdrant_ok = True
    try:
        await asyncio.to_thread(stickers_store.upsert_stickers, [record])
    except Exception as exc:
        qdrant_ok = False
        logger.error("Ошибка индексации стикера (%s) в Qdrant: %s", file_unique_id, exc)

    total_learned = await asyncio.to_thread(state.count_learned_stickers)
    emotion = record.get("emotion") or "без эмоции"
    text_on = record.get("text_on_sticker") or ""

    if qdrant_ok:
        lines = [f"✅ Стикер добавлен в базу ({emotion})."]
    else:
        lines = [
            (
                f"⚠️ Стикер сохранён в БД ({emotion}), но индексация в Qdrant не удалась — "
                "подтянется при следующем запуске."
            )
        ]
    if text_on:
        lines.append(f"Текст: «{text_on}»")
    lines.append(f"Всего выученных стикеров: {total_learned}")
    await message.reply_text("\n".join(lines))


async def _import_sticker_pack(
    *,
    pack_name: str,
    pack_key: str,
    added_by: int,
    context: ContextTypes.DEFAULT_TYPE,
    status_msg: Any,
) -> None:
    """Background worker that fetches, captions, persists, and indexes a sticker pack."""
    try:
        try:
            sticker_set = await context.bot.get_sticker_set(pack_name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Не удалось получить стикерпак '%s': %s", pack_name, exc)
            await _safe_edit_text(
                status_msg,
                f"❌ Не удалось загрузить стикерпак {pack_name}: проверь имя набора.",
            )
            return

        all_stickers = list(getattr(sticker_set, "stickers", None) or ())
        if not all_stickers:
            await _safe_edit_text(status_msg, f"📦 Стикерпак {pack_name} пуст.")
            return

        truncated = len(all_stickers) > _ADDPACK_MAX_STICKERS
        stickers_to_process = all_stickers[:_ADDPACK_MAX_STICKERS]

        existing_records = await asyncio.to_thread(state.list_learned_stickers)
        known_unique_ids = {
            str(rec.get("file_unique_id") or "").strip()
            for rec in existing_records
            if isinstance(rec, dict) and str(rec.get("file_unique_id") or "").strip()
        }

        added = 0
        skipped = 0
        failed = 0
        caption_calls = 0
        new_records: list[dict[str, Any]] = []
        seen_in_pack: set[str] = set()

        for sticker in stickers_to_process:
            file_id = str(getattr(sticker, "file_id", "") or "").strip()
            unique_id = str(getattr(sticker, "file_unique_id", "") or "").strip()
            if not file_id or not unique_id:
                failed += 1
                continue
            if unique_id in known_unique_ids or unique_id in seen_in_pack:
                skipped += 1
                continue
            seen_in_pack.add(unique_id)

            visual = _resolve_sticker_visual(sticker)
            if visual is None:
                failed += 1
                continue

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
                    continue

                caption_calls += 1
                emoji = str(getattr(sticker, "emoji", "") or "")
                sticker_set_name = str(getattr(sticker, "set_name", "") or pack_name)
                caption_data = await vision.caption_sticker_for_index(
                    bytes(image_bytes),
                    mime_type=mime_type,
                    emoji=emoji,
                    set_name=sticker_set_name,
                )
                if caption_data is None:
                    failed += 1
                    continue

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
                    continue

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

        qdrant_note = ""
        if new_records:
            try:
                await asyncio.to_thread(stickers_store.upsert_stickers, new_records)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "Ошибка пакетной индексации стикерпака '%s' в Qdrant: %s",
                    pack_name,
                    exc,
                )
                qdrant_note = (
                    "\n⚠️ Индексация в Qdrant не удалась — "
                    "стикеры сохранены в БД и подтянутся при следующем запуске."
                )

        total_learned = await asyncio.to_thread(state.count_learned_stickers)
        lines = [
            f"✅ Стикерпак {pack_name} обработан.",
            f"Добавлено: {added} · Пропущено: {skipped} · Ошибок: {failed}",
            f"Всего выученных стикеров: {total_learned}",
        ]
        if truncated:
            lines.append(
                f"(Обработаны первые {_ADDPACK_MAX_STICKERS} из {len(all_stickers)} стикеров.)"
            )
        if qdrant_note:
            lines.append(qdrant_note.lstrip("\n"))
        await _safe_edit_text(status_msg, "\n".join(lines))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("Непредвиденная ошибка импорта стикерпака '%s': %s", pack_name, exc)
        await _safe_edit_text(
            status_msg,
            f"❌ Ошибка при загрузке стикерпака {pack_name}.",
        )
    finally:
        _ACTIVE_PACK_IMPORTS.discard(pack_key)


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
        await message.reply_text(f"⏳ Стикерпак {pack_name} уже загружается.")
        return

    _ACTIVE_PACK_IMPORTS.add(pack_key)
    try:
        status_msg = await message.reply_text(f"📦 Загружаю стикерпак {pack_name}...")
        task = asyncio.create_task(
            _import_sticker_pack(
                pack_name=pack_name,
                pack_key=pack_key,
                added_by=user.id,
                context=context,
                status_msg=status_msg,
            )
        )
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)
    except Exception:
        _ACTIVE_PACK_IMPORTS.discard(pack_key)
        raise
