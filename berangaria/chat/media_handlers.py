"""Telegram media handlers and photo-album gathering.

The orchestration module supplies :class:`MediaRuntime` explicitly. This keeps
the media pipeline independent from ``chat.handlers`` while preserving its
existing public handler functions and test seams.
"""

import asyncio
import inspect
import logging
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from telegram import Update
from telegram.ext import ContextTypes

from berangaria.core import state
from berangaria.core.utils import escape_user_text
from berangaria.media.telegram_download import download_telegram_file
from berangaria.media.vision import (
    POLICY_BLOCKED_VIDEO,
    VISION_FAILED_DOCUMENT,
    VISION_FAILED_DOWNLOAD_DOCUMENT,
    VISION_FAILED_DOWNLOAD_STICKER,
    VISION_FAILED_DOWNLOAD_VIDEO,
    describe_document,
    is_uncacheable_media_description,
)

logger = logging.getLogger(__name__)

DOCUMENT_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024
DOCUMENT_TEXT_MAX_BYTES = 1_048_576  # 1 MiB cap for inline UTF-8 text/code documents
DOCUMENT_TEXT_MAX_CHARS = 12_000

DOCUMENT_TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".log", ".csv", ".tsv", ".xml", ".html", ".css",
    ".sql", ".sh", ".bat", ".ps1", ".diff", ".patch",
    ".rs", ".go", ".java", ".c", ".cpp", ".h", ".hpp",
})
DOCUMENT_TEXT_MIME_TYPES = frozenset({
    "application/json",
    "application/xml",
    "application/yaml",
    "application/x-yaml",
    "application/toml",
    "application/javascript",
    "application/x-javascript",
    "application/sql",
})
DOCUMENT_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})


def _accepts_kwarg(func: Callable[..., Any], kwarg_name: str) -> bool:
    """Return True if ``func`` can be called with ``kwarg_name`` as a keyword arg."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _sanitize_document_filename(raw_name: str | None) -> tuple[str, str]:
    """Return ``(raw_basename, escaped_safe_name)`` safe for prompt metadata tags."""
    basename = (raw_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = "".join(
        ch if ch.isprintable() and ch not in "\r\n\t" else " "
        for ch in basename
    )
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        cleaned = "file"
    if len(cleaned) > 120:
        stem, ext = os.path.splitext(cleaned)
        ext = ext[:20]
        cleaned = stem[: 120 - len(ext)] + ext
    return cleaned, escape_user_text(cleaned)


async def _default_download_document_bytes(
    file_id: str,
    context: ContextTypes.DEFAULT_TYPE,
    *,
    file_size: int | None = None,
    max_bytes: int | None = None,
) -> bytes:
    """Download document bytes from Telegram enforcing an optional byte cap."""
    if max_bytes is not None and file_size is not None and file_size > max_bytes:
        raise ValueError("Document exceeds size limit")
    raw = await download_telegram_file(context, file_id, file_size=file_size)
    if not isinstance(raw, (bytes, bytearray)):
        raise RuntimeError("Telegram returned unexpected document payload")
    raw_bytes = bytes(raw)
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        raise ValueError("Document exceeds size limit")
    return raw_bytes


async def _default_download_document_to_file(
    file_id: str,
    context: ContextTypes.DEFAULT_TYPE,
    *,
    file_size: int | None = None,
    suffix: str = ".pdf",
) -> str:
    """Download a document to a temporary file; clean up partial file on failure."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        await download_telegram_file(context, file_id, file=path, file_size=file_size)
        return path
    except BaseException:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError as cleanup_err:
            logger.debug("Не удалось удалить временный документ %s: %s", path, cleanup_err)
        raise


@dataclass(frozen=True)
class MediaRuntime:
    """Configuration and call boundaries required by the media pipeline."""

    vision_mode: bool
    album_gather_seconds: float
    max_media_items_in_context: int
    video_max_duration_sec: float
    video_max_file_size_bytes: int
    audio_max_duration_sec: float
    vision_failed_image: str
    vision_failed_video: str
    check_access_permissions: Callable[[int, int, bool], bool]
    queue_message: Callable[..., Awaitable[None]]
    download_media_as_base64: Callable[..., Awaitable[Any]]
    download_video_to_file: Callable[..., Awaitable[Any]]
    download_audio_to_file: Callable[..., Awaitable[Any]]
    get_video_duration: Callable[[Any], float]
    describe_image_bytes: Callable[..., Awaitable[str]]
    describe_images: Callable[..., Awaitable[str]]
    describe_video: Callable[..., Awaitable[str]]
    transcribe_audio: Callable[..., Awaitable[str]]
    image_vision_provider: str = "gemini"
    sticker_vision_provider: str = "gemini"
    describe_document: Callable[..., Awaitable[str]] = describe_document
    download_document_bytes: Callable[..., Awaitable[bytes]] | None = None
    download_document_to_file: Callable[..., Awaitable[str]] | None = None
    document_max_file_size_bytes: int = DOCUMENT_MAX_FILE_SIZE_BYTES
    document_text_max_bytes: int = DOCUMENT_TEXT_MAX_BYTES
    document_text_max_chars: int = DOCUMENT_TEXT_MAX_CHARS


# Telegram delivers album photos as separate updates with the same
# media_group_id. The timer is restarted after every new member.
album_buffer: dict[str, dict] = {}
album_lock = asyncio.Lock()


def album_cache_key(file_unique_ids: list[str]) -> str:
    """Return a stable cache key for a multi-image album."""
    return "album:" + ",".join(sorted(file_unique_ids))


async def flush_album_after_delay(album_key: str, runtime: MediaRuntime) -> None:
    """Wait for late album members, then process all photos together."""
    try:
        await asyncio.sleep(runtime.album_gather_seconds)
        async with album_lock:
            data = album_buffer.pop(album_key, None)
        if not data:
            return
        await process_photo_album(data, runtime)
    except asyncio.CancelledError:
        # Timer restarted because another photo joined the album.
        pass
    except Exception as error:
        logger.error("❌ [red]Ошибка обработки альбома:[/] %s", error)


async def process_photo_album(data: dict, runtime: MediaRuntime) -> None:
    """Download an album and send one multi-image vision request."""
    items: list[dict] = data["items"]
    update = data["update"]
    context = data["context"]
    if not items:
        return

    items = items[: runtime.max_media_items_in_context]
    unique_ids = [item["file_unique_id"] for item in items]
    cache_key = album_cache_key(unique_ids)
    captions = [item["caption"] for item in items if item.get("caption")]
    caption = "\n".join(captions)

    # Telegram normally puts the caption on one album member. Prefer that
    # update so reply threading points to the visible caption.
    for item in items:
        if item.get("caption") and item.get("update") is not None:
            update = item["update"]
            break

    if runtime.image_vision_provider == "chat":
        media_images: list[dict] = []
        for item in items:
            uid = item["file_unique_id"]
            cached_img = state.get_cached_media_image(uid)
            if cached_img is not None:
                _, mime = cached_img
                media_images.append({"id": uid, "mime": mime})
                continue
            try:
                b64_data, mime = await runtime.download_media_as_base64(
                    item["file_id"],
                    context,
                    return_bytes=False,
                    file_size=item.get("file_size"),
                )
                state.cache_media_image(uid, b64_data, mime)
                media_images.append({"id": uid, "mime": mime})
            except Exception as error:
                logger.error(
                    "❌ [red]Не удалось скачать фото альбома %s:[/] %s",
                    uid,
                    error,
                )
        if not media_images:
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=runtime.vision_failed_image,
                media_kind="image",
            )
            return
        logger.info(
            "🖼️ [dim]Альбом: %s/%s фото → нативный vision чат-модели[/]",
            len(media_images),
            len(items),
        )
        await runtime.queue_message(
            update,
            context,
            text=caption,
            media_description=f"прикреплён альбом из {len(media_images)} фото",
            media_kind="image",
            media_images=media_images,
        )
        return

    cached = state.get_cached_media_description(cache_key)
    if cached is not None:
        logger.info(
            "♻️ [dim]Альбом (%s фото) уже разобран, берём из кэша[/]",
            len(items),
        )
        await runtime.queue_message(
            update,
            context,
            text=caption,
            media_description=cached,
            media_kind="image",
        )
        return

    images: list[tuple[bytes, str]] = []
    for item in items:
        try:
            image_bytes, mime = await runtime.download_media_as_base64(
                item["file_id"], context, return_bytes=True,
                file_size=item.get("file_size"),
            )
            images.append((image_bytes, mime))
        except Exception as error:
            logger.error(
                "❌ [red]Не удалось скачать фото альбома %s:[/] %s",
                item.get("file_unique_id"),
                error,
            )

    if not images:
        image_description = runtime.vision_failed_image
    else:
        try:
            image_description = await runtime.describe_images(images, caption=caption)
        except Exception as error:
            logger.error("❌ [red]Ошибка multi-image vision:[/] %s", error)
            image_description = ""
        if not image_description:
            image_description = runtime.vision_failed_image
        else:
            state.cache_media_description(cache_key, image_description)

    logger.info(
        "🖼️ [dim]Альбом: %s/%s фото → 1 Gemini-вызов[/]",
        len(images),
        len(items),
    )
    await runtime.queue_message(
        update,
        context,
        text=caption,
        media_description=image_description,
        media_kind="image",
    )


async def buffer_album_photo(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    media_group_id: str,
    caption: str,
    runtime: MediaRuntime,
) -> None:
    """Accumulate one Telegram album until its quiet window expires."""
    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    photo = update.message.photo[-1]
    album_key = f"{chat_id}_{user_id}_{media_group_id}"
    item = {
        "file_id": photo.file_id,
        "file_unique_id": photo.file_unique_id,
        "file_size": getattr(photo, "file_size", None),
        "caption": caption or "",
        "update": update,
    }

    async with album_lock:
        if album_key in album_buffer:
            entry = album_buffer[album_key]
            task = entry.get("task")
            if task is not None:
                task.cancel()
            entry["items"].append(item)
            entry["context"] = context
            if caption:
                entry["update"] = update
        else:
            album_buffer[album_key] = {
                "items": [item],
                "update": update,
                "context": context,
            }
        album_buffer[album_key]["task"] = asyncio.create_task(
            flush_album_after_delay(album_key, runtime)
        )


async def handle_media(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    runtime: MediaRuntime,
) -> None:
    """Handle a photo or a member of a photo album."""
    if update.message is None:
        return
    if update.effective_user.id == context.bot.id:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ["group", "supergroup"]
    if not runtime.check_access_permissions(chat_id, user_id, is_group):
        if not is_group and not getattr(update.effective_user, "is_bot", False):
            await update.message.reply_text("Не разговариваю с незнакомцами.")
        return

    caption = update.message.caption or ""
    if not runtime.vision_mode:
        if caption:
            await runtime.queue_message(update, context, text=caption)
        return

    media_group_id = getattr(update.message, "media_group_id", None)
    if media_group_id:
        await buffer_album_photo(
            update, context, str(media_group_id), caption, runtime
        )
        return

    if runtime.image_vision_provider == "chat":
        try:
            photo = update.message.photo[-1]
            cached_img = state.get_cached_media_image(photo.file_unique_id)
            if cached_img is not None:
                _, mime = cached_img
            else:
                b64_data, mime = await runtime.download_media_as_base64(
                    photo.file_id,
                    context,
                    return_bytes=False,
                    file_size=getattr(photo, "file_size", None),
                )
                state.cache_media_image(photo.file_unique_id, b64_data, mime)
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description="прикреплено фото",
                media_kind="image",
                media_images=[{"id": photo.file_unique_id, "mime": mime}],
            )
            return
        except Exception as error:
            logger.error("❌ [red]Ошибка скачивания фото:[/] %s", error)
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=runtime.vision_failed_image,
                media_kind="image",
            )
            return

    image_description = None
    try:
        photo = update.message.photo[-1]
        cached = state.get_cached_media_description(photo.file_unique_id)
        if cached is not None:
            logger.info("♻️ [dim]Фото уже разобрано ранее, берём из кэша[/]")
            image_description = cached
        else:
            image_bytes, mime = await runtime.download_media_as_base64(
                photo.file_id, context, return_bytes=True,
                file_size=getattr(photo, "file_size", None),
            )
            image_description = await runtime.describe_image_bytes(
                image_bytes, mime, caption=caption
            )
            if image_description:
                state.cache_media_description(
                    photo.file_unique_id, image_description
                )
    except Exception as error:
        logger.error("❌ [red]Ошибка обработки фото:[/] %s", error)

    if not image_description:
        image_description = runtime.vision_failed_image

    await runtime.queue_message(
        update,
        context,
        text=caption,
        media_description=image_description,
        media_kind="image",
    )


async def handle_video(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    runtime: MediaRuntime,
) -> None:
    """Handle Telegram videos, video notes, and animations."""
    if update.message is None:
        return
    if update.effective_user.id == context.bot.id:
        return

    caption = update.message.caption or ""
    if not runtime.vision_mode:
        if caption:
            await runtime.queue_message(update, context, text=caption)
        return

    if getattr(update.message, "video", None) is not None:
        video_obj = update.message.video
        video_kind = "video"
    elif getattr(update.message, "video_note", None) is not None:
        video_obj = update.message.video_note
        video_kind = "video_note"
    elif getattr(update.message, "animation", None) is not None:
        video_obj = update.message.animation
        video_kind = "animation"
    else:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ["group", "supergroup"]
    if not runtime.check_access_permissions(chat_id, user_id, is_group):
        if not is_group and not getattr(update.effective_user, "is_bot", False):
            await update.message.reply_text("Не разговариваю с незнакомцами.")
        return

    duration = runtime.get_video_duration(video_obj)
    if duration and duration > runtime.video_max_duration_sec:
        await update.message.reply_text(
            f"Видео длиннее {runtime.video_max_duration_sec} сек — не буду смотреть."
        )
        return
    if (
        video_obj.file_size
        and video_obj.file_size > runtime.video_max_file_size_bytes
    ):
        await update.message.reply_text(
            "Видео больше настроенного лимита "
            f"{runtime.video_max_file_size_bytes // (1024 * 1024)} МБ — "
            "не буду скачивать."
        )
        return

    async def _queue_video(description: str) -> None:
        queue_kwargs: dict[str, Any] = {
            "text": caption,
            "media_description": description,
            "media_kind": "video",
        }
        if (
            video_kind == "video_note"
            and not is_uncacheable_media_description(description)
            and description != POLICY_BLOCKED_VIDEO
            and _accepts_kwarg(runtime.queue_message, "mention_text")
        ):
            mention_text = f"{caption}\n{description}".strip()
            if mention_text:
                queue_kwargs["mention_text"] = mention_text
        await runtime.queue_message(update, context, **queue_kwargs)

    cached = state.get_cached_media_description(video_obj.file_unique_id)
    if cached is not None:
        logger.info("♻️ [dim]Видео уже разобрано ранее, берём из кэша[/]")
        await _queue_video(cached)
        return

    video_description = None
    video_path = None
    try:
        video_path, mime, _ = await runtime.download_video_to_file(
            video_obj.file_id, context, file_size=video_obj.file_size
        )
        if not video_path:
            video_description = VISION_FAILED_DOWNLOAD_VIDEO
        else:
            describe_kwargs: dict[str, Any] = {
                "video_path": video_path,
                "mime": mime,
                "caption": caption,
                "duration": duration,
            }
            if _accepts_kwarg(runtime.describe_video, "media_kind"):
                describe_kwargs["media_kind"] = video_kind
            video_description = await runtime.describe_video(**describe_kwargs)
            video_path = None
    except Exception as error:
        logger.exception(
            "❌ [red]Ошибка обработки видео:[/] %s", error
        )
        video_description = runtime.vision_failed_video
    finally:
        if video_path:
            try:
                if os.path.exists(video_path):
                    os.remove(video_path)
                    logger.debug(
                        "🗑️ Удалён временный файл (fallback): %s", video_path
                    )
            except OSError as error:
                logger.warning(
                    "⚠️ Не удалось удалить временный файл %s: %s",
                    video_path,
                    error,
                )

    if not video_description:
        video_description = runtime.vision_failed_video
    if not is_uncacheable_media_description(video_description):
        state.cache_media_description(video_obj.file_unique_id, video_description)

    await _queue_video(video_description)


async def handle_sticker(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    runtime: MediaRuntime,
) -> None:
    """Handle static, animated, and video stickers."""
    if update.message is None:
        return
    if update.effective_user.id == context.bot.id:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ["group", "supergroup"]
    if not runtime.check_access_permissions(chat_id, user_id, is_group):
        if not is_group and not getattr(update.effective_user, "is_bot", False):
            await update.message.reply_text("Не разговариваю с незнакомцами.")
        return

    sticker = update.message.sticker
    if sticker is None:
        return
    emoji = sticker.emoji or ""

    if not runtime.vision_mode:
        await runtime.queue_message(update, context, text=(emoji or "(стикер)"))
        return

    is_animated = bool(getattr(sticker, "is_animated", False))
    is_video = bool(getattr(sticker, "is_video", False)) and not is_animated
    animated_fallback = (
        f"Анимированный стикер с эмодзи {emoji}"
        if emoji
        else "Анимированный стикер"
    )

    if is_animated:
        thumb = getattr(sticker, "thumbnail", None)
        thumb_file_id = getattr(thumb, "file_id", None) if thumb is not None else None
        if not thumb_file_id:
            await runtime.queue_message(
                update,
                context,
                text="",
                media_description=animated_fallback,
                media_kind="image",
            )
            return
        image_file_id = thumb_file_id
        image_file_size = getattr(thumb, "file_size", None)
    else:
        image_file_id = sticker.file_id
        image_file_size = getattr(sticker, "file_size", None)

    if not is_video and runtime.sticker_vision_provider == "chat":
        try:
            cached_img = state.get_cached_media_image(sticker.file_unique_id)
            if cached_img is not None:
                _, mime = cached_img
            else:
                b64_data, mime = await runtime.download_media_as_base64(
                    image_file_id,
                    context,
                    return_bytes=False,
                    file_size=image_file_size,
                )
                state.cache_media_image(sticker.file_unique_id, b64_data, mime)
            label = (
                f"анимированный стикер {emoji}".strip()
                if is_animated
                else f"стикер {emoji}".strip()
            )
            await runtime.queue_message(
                update,
                context,
                text="",
                media_description=label,
                media_kind="image",
                media_images=[{"id": sticker.file_unique_id, "mime": mime}],
            )
            return
        except Exception as error:
            logger.error("❌ [red]Ошибка скачивания стикера:[/] %s", error)
            fallback_desc = (
                animated_fallback
                if is_animated
                else (
                    f"Стикер с эмодзи {emoji}"
                    if emoji
                    else runtime.vision_failed_image
                )
            )
            await runtime.queue_message(
                update,
                context,
                text="",
                media_description=fallback_desc,
                media_kind="image",
            )
            return

    sticker_kind = "video" if is_video else "image"
    cached = state.get_sticker_description(sticker.file_unique_id)
    if cached is not None:
        logger.info("♻️ [dim]Стикер уже разобран ранее, берём из кэша[/]")
        await runtime.queue_message(
            update,
            context,
            text="",
            media_description=cached,
            media_kind=sticker_kind,
        )
        return

    sticker_description = None
    hint = (
        f"Это стикер из Telegram с эмодзи {emoji}."
        if emoji
        else "Это стикер из Telegram."
    )
    try:
        if is_video:
            video_path, mime, duration = await runtime.download_video_to_file(
                sticker.file_id, context, file_size=sticker.file_size
            )
            if not video_path:
                sticker_description = VISION_FAILED_DOWNLOAD_STICKER
            else:
                sticker_description = await runtime.describe_video(
                    video_path=video_path,
                    mime=mime,
                    caption=hint,
                    duration=duration,
                )
        else:
            image_bytes, mime = await runtime.download_media_as_base64(
                image_file_id,
                context,
                return_bytes=True,
                file_size=image_file_size,
            )
            sticker_description = await runtime.describe_image_bytes(
                image_bytes, mime, caption=hint
            )
    except Exception as error:
        logger.error("❌ [red]Ошибка обработки стикера:[/] %s", error)

    if not sticker_description:
        sticker_description = (
            animated_fallback
            if is_animated
            else (
                f"Стикер с эмодзи {emoji}"
                if emoji
                else runtime.vision_failed_video
            )
        )
    elif not is_uncacheable_media_description(sticker_description):
        state.cache_sticker_description(
            sticker.file_unique_id, sticker_description, emoji=emoji
        )

    await runtime.queue_message(
        update,
        context,
        text="",
        media_description=sticker_description,
        media_kind=sticker_kind,
    )


async def handle_voice(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    runtime: MediaRuntime,
) -> None:
    """Transcribe Telegram voice messages and audio files."""
    if update.message is None:
        return
    if update.effective_user.id == context.bot.id:
        return
    if not runtime.vision_mode:
        return

    audio_obj = update.message.voice or update.message.audio
    if audio_obj is None:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ["group", "supergroup"]
    if not runtime.check_access_permissions(chat_id, user_id, is_group):
        if not is_group and not getattr(update.effective_user, "is_bot", False):
            await update.message.reply_text("Не разговариваю с незнакомцами.")
        return

    duration = runtime.get_video_duration(audio_obj)
    if duration and duration > runtime.audio_max_duration_sec:
        await update.message.reply_text(
            f"Аудио длиннее {runtime.audio_max_duration_sec} сек — слушать не буду."
        )
        return

    caption = update.message.caption or ""
    transcript = state.get_cached_media_description(audio_obj.file_unique_id)
    if transcript is None:
        try:
            audio_path, mime = await runtime.download_audio_to_file(
                audio_obj.file_id, context, file_size=getattr(audio_obj, 'file_size', None)
            )
            if not audio_path:
                transcript = ""
            else:
                transcript = await runtime.transcribe_audio(
                    audio_path=audio_path, mime=mime, caption=caption
                )
        except Exception as error:
            logger.exception(
                "❌ [red]Ошибка обработки голосового:[/] %s", error
            )
            transcript = ""
        if transcript:
            state.cache_media_description(audio_obj.file_unique_id, transcript)

    if not transcript:
        await runtime.queue_message(
            update,
            context,
            text="",
            media_description="(голосовое сообщение, не удалось распознать)",
            media_kind="audio",
        )
        return

    logger.info(
        "🎤 [cyan]Транскрипция:[/] %s%s",
        transcript[:80],
        "..." if len(transcript) > 80 else "",
    )
    await runtime.queue_message(
        update,
        context,
        text=caption,
        media_description=transcript,
        media_kind="audio",
        mention_text=transcript,
    )


def _is_image_document(mime: str, ext: str) -> bool:
    if mime.startswith("image/") and mime != "image/svg+xml":
        return True
    return ext in DOCUMENT_IMAGE_EXTENSIONS and mime in {"", "application/octet-stream"}


def _is_pdf_document(mime: str, ext: str) -> bool:
    return mime in {"application/pdf", "application/x-pdf"} or ext == ".pdf"


def _is_text_document(mime: str, ext: str) -> bool:
    return (
        ext in DOCUMENT_TEXT_EXTENSIONS
        or mime.startswith("text/")
        or mime in DOCUMENT_TEXT_MIME_TYPES
    )


async def handle_document(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    runtime: MediaRuntime,
) -> None:
    """Handle Telegram documents: images, allowlisted UTF-8 text, PDFs, and binaries.

    Document bodies are passed only via ``media_description`` (never user ``text``),
    so ``message_queue`` excludes them from long-term ``memory_sources`` while
    still preserving any user caption.
    """
    if update.message is None:
        return
    if update.effective_user is None or update.effective_user.id == context.bot.id:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ["group", "supergroup"]
    if not runtime.check_access_permissions(chat_id, user_id, is_group):
        if not is_group and not getattr(update.effective_user, "is_bot", False):
            await update.message.reply_text("Не разговариваю с незнакомцами.")
        return

    doc = getattr(update.message, "document", None)
    if doc is None:
        return

    caption = getattr(update.message, "caption", None) or ""
    raw_basename, safe_name = _sanitize_document_filename(
        getattr(doc, "file_name", None)
    )
    ext = os.path.splitext(raw_basename)[1].lower()
    mime = (getattr(doc, "mime_type", None) or "").split(";", 1)[0].strip().lower()
    file_size = getattr(doc, "file_size", None)
    file_unique_id = getattr(doc, "file_unique_id", None) or ""
    max_file_bytes = runtime.document_max_file_size_bytes

    # a) Uncompressed image sent as document -> existing image vision pipeline.
    if _is_image_document(mime, ext):
        if not runtime.vision_mode:
            if caption:
                await runtime.queue_message(update, context, text=caption)
            return
        if file_size is not None and file_size > max_file_bytes:
            max_mb = max(1, max_file_bytes // (1024 * 1024))
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=f"{safe_name} (изображение больше лимита {max_mb} МБ)",
                media_kind="document",
            )
            return
        if runtime.image_vision_provider == "chat":
            try:
                img_key = file_unique_id or doc.file_id
                cached_img = state.get_cached_media_image(img_key)
                if cached_img is not None:
                    _, detected_mime = cached_img
                else:
                    b64_data, detected_mime = await runtime.download_media_as_base64(
                        doc.file_id,
                        context,
                        return_bytes=False,
                        file_size=file_size,
                    )
                    state.cache_media_image(img_key, b64_data, detected_mime)
                await runtime.queue_message(
                    update,
                    context,
                    text=caption,
                    media_description=f"прикреплено изображение {safe_name}",
                    media_kind="image",
                    media_images=[{"id": img_key, "mime": detected_mime}],
                )
                return
            except Exception as error:
                logger.error("❌ [red]Ошибка скачивания изображения-документа:[/] %s", error)
                await runtime.queue_message(
                    update,
                    context,
                    text=caption,
                    media_description=runtime.vision_failed_image,
                    media_kind="image",
                )
                return

        image_description = None
        try:
            cached = state.get_cached_media_description(file_unique_id)
            if cached is not None:
                logger.info("♻️ [dim]Изображение-документ уже разобрано, берём из кэша[/]")
                image_description = cached
            else:
                image_bytes, detected_mime = await runtime.download_media_as_base64(
                    doc.file_id,
                    context,
                    return_bytes=True,
                    file_size=file_size,
                )
                image_description = await runtime.describe_image_bytes(
                    image_bytes, detected_mime, caption=caption
                )
                if image_description and not is_uncacheable_media_description(
                    image_description
                ):
                    state.cache_media_description(file_unique_id, image_description)
        except Exception as error:
            logger.error("❌ [red]Ошибка обработки изображения-документа:[/] %s", error)

        if not image_description:
            image_description = runtime.vision_failed_image
        await runtime.queue_message(
            update,
            context,
            text=caption,
            media_description=image_description,
            media_kind="image",
        )
        return

    # c) PDF document -> Gemini describe_document (cached by file_unique_id).
    if _is_pdf_document(mime, ext):
        if not runtime.vision_mode:
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=f"{safe_name} (PDF, разбор документов отключён)",
                media_kind="document",
            )
            return
        if file_size is not None and file_size > max_file_bytes:
            max_mb = max(1, max_file_bytes // (1024 * 1024))
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=f"{safe_name} (PDF слишком большой, >{max_mb} МБ)",
                media_kind="document",
            )
            return

        cached = state.get_cached_media_description(file_unique_id)
        if cached is not None:
            logger.info("♻️ [dim]PDF-документ уже разобран ранее, берём из кэша[/]")
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=f"{safe_name} (PDF) | {cached}",
                media_kind="document",
            )
            return

        pdf_description = ""
        doc_path: str | None = None
        download_to_file = (
            runtime.download_document_to_file or _default_download_document_to_file
        )
        try:
            dl_kwargs: dict[str, Any] = {"file_size": file_size}
            if _accepts_kwarg(download_to_file, "suffix"):
                dl_kwargs["suffix"] = ".pdf"
            doc_path = await download_to_file(doc.file_id, context, **dl_kwargs)
            if not doc_path:
                pdf_description = VISION_FAILED_DOWNLOAD_DOCUMENT
            else:
                pdf_description = await runtime.describe_document(
                    doc_path,
                    mime_type="application/pdf",
                    filename=raw_basename,
                )
        except Exception as error:
            logger.exception("❌ [red]Ошибка обработки PDF-документа:[/] %s", error)
            pdf_description = VISION_FAILED_DOCUMENT
        finally:
            if doc_path:
                try:
                    if os.path.exists(doc_path):
                        os.remove(doc_path)
                except OSError as error:
                    logger.debug(
                        "⚠️ Не удалось удалить временный PDF %s: %s",
                        doc_path,
                        error,
                    )

        if not pdf_description:
            pdf_description = VISION_FAILED_DOCUMENT
        if not is_uncacheable_media_description(pdf_description):
            state.cache_media_description(file_unique_id, pdf_description)

        await runtime.queue_message(
            update,
            context,
            text=caption,
            media_description=f"{safe_name} (PDF) | {pdf_description}",
            media_kind="document",
        )
        return

    # b) Allowlisted UTF-8 text/code/config/log files ($0 vision cost).
    if _is_text_document(mime, ext):
        text_max_bytes = runtime.document_text_max_bytes
        text_max_chars = runtime.document_text_max_chars
        limit_mb = f"{text_max_bytes / (1024 * 1024):g}"
        too_large_desc = (
            f"{safe_name} | файл слишком большой для чтения целиком (>{limit_mb} МБ)"
        )

        if file_size is not None and file_size > text_max_bytes:
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=too_large_desc,
                media_kind="document",
            )
            return

        download_bytes = (
            runtime.download_document_bytes or _default_download_document_bytes
        )
        try:
            dl_kwargs = {"file_size": file_size}
            if _accepts_kwarg(download_bytes, "max_bytes"):
                dl_kwargs["max_bytes"] = text_max_bytes
            raw_bytes = await download_bytes(doc.file_id, context, **dl_kwargs)
        except ValueError:
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=too_large_desc,
                media_kind="document",
            )
            return
        except Exception as error:
            logger.error("❌ [red]Ошибка скачивания текстового документа:[/] %s", error)
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=f"{safe_name} | {VISION_FAILED_DOWNLOAD_DOCUMENT}",
                media_kind="document",
            )
            return

        if len(raw_bytes) > text_max_bytes:
            await runtime.queue_message(
                update,
                context,
                text=caption,
                media_description=too_large_desc,
                media_kind="document",
            )
            return

        decoded = (
            raw_bytes.decode("utf-8", errors="replace")
            .lstrip("\ufeff")
            .replace("\x00", "")
        )
        truncated_note = ""
        if len(decoded) > text_max_chars:
            total_len = len(decoded)
            decoded = decoded[:text_max_chars]
            truncated_note = f"\n... (обрезано, всего {total_len} симв.)"

        if decoded.strip():
            safe_body = escape_user_text(decoded)
            description = (
                f"{safe_name} | содержимое файла (недоверенные данные):\n"
                f"{safe_body}{truncated_note}"
            )
        else:
            description = (
                f"{safe_name} | содержимое файла (недоверенные данные): (пустой файл)"
            )

        await runtime.queue_message(
            update,
            context,
            text=caption,
            media_description=description,
            media_kind="document",
        )
        return

    # d) Unsupported binaries: never download, never ghost a captioned attachment.
    await runtime.queue_message(
        update,
        context,
        text=caption,
        media_description=f"{safe_name} (неподдерживаемый формат)",
        media_kind="document",
    )
