import asyncio
import logging
import os
import time
from functools import wraps

import httpx
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReactionTypeEmoji,
    Update,
)
from telegram.error import BadRequest, Conflict, NetworkError, TimedOut
from telegram.ext import ContextTypes

from berangaria.analytics import store as analytics_store
from berangaria.chat import analytics_ui, health, media_handlers, message_queue
from berangaria.chat.ambient_decision import decide_ambient_reply
from berangaria.chat.llm_client import send_llm_request, summarize_history
from berangaria.config import (
    ADMIN_ALERT_CHAT_ID,
    ADMIN_MODE,
    ALLOWED_GROUPS,
    ALLOWED_USERS,
    AUDIO_MAX_DURATION_SEC,
    IMAGE_VISION_PROVIDER,
    LOG_MESSAGE_PREVIEW_CHARS,
    MAX_BUFFERED_CHARS,
    MAX_BUFFERED_MESSAGES,
    MAX_CONTEXT_TOKENS,
    MAX_MEDIA_ITEMS_IN_CONTEXT,
    MESSAGE_DEBOUNCE_SECONDS,
    OWNER_USER_ID,
    STICKER_VISION_PROVIDER,
    SUMMARY_INTERVAL,
    VIDEO_MAX_DURATION_SEC,
    VIDEO_MAX_FILE_SIZE_BYTES,
    VISION_MODE,
)
from berangaria.core import alerts, polling_diagnostics, state
from berangaria.core.logging_setup import flush_log_handlers
from berangaria.core.state import (
    _buffer_lock,
    api_call_count,
    chat_tokens,
    get_history_key,
    get_history_lock,
    get_turn_lock,
    histories,
    message_buffer,
    save_history,
    touch_activity,
)
from berangaria.core.utils import (
    download_audio_to_file,
    download_media_as_base64,
    download_video_to_file,
    escape_user_text,
    get_video_duration,
    is_bot_mentioned,
    next_summary_run,
    now_local,
    should_reply_randomly,
    strip_tiktok_urls,
)
from berangaria.media.vision import (
    VISION_FAILED_IMAGE,
    VISION_FAILED_VIDEO,
    describe_document,
    describe_image_bytes,
    describe_images,
    describe_video,
    transcribe_audio,
)
from berangaria.memory.pipeline import (
    abandon_memory_sources,
    enqueue_memory_source,
    release_memory_sources,
)

logger = logging.getLogger(__name__)

# Telegram delivers album photos as separate updates with the same media_group_id.
# Wait after the last photo so we can download them all and describe in one Gemini call.
ALBUM_GATHER_SECONDS = 1.2
_album_buffer = media_handlers.album_buffer
_album_lock = media_handlers.album_lock

KNOCK_PER_TARGET_COOLDOWN_SECONDS = 24 * 3600.0
KNOCK_GLOBAL_WINDOW_SECONDS = 3600.0
KNOCK_GLOBAL_MAX_PER_WINDOW = 10
_knock_target_last_sent: dict[tuple[str, int], float] = {}
_knock_global_timestamps: list[float] = []


def reset_knock_throttle() -> None:
    """Clear in-memory unauthorized-human knock rate-limit state (for tests)."""
    _knock_target_last_sent.clear()
    _knock_global_timestamps.clear()


def _queue_runtime() -> message_queue.QueueRuntime:
    """Snapshot queue settings and patchable boundaries for one enqueue call."""
    return message_queue.QueueRuntime(
        message_debounce_seconds=MESSAGE_DEBOUNCE_SECONDS,
        max_media_items_in_context=MAX_MEDIA_ITEMS_IN_CONTEXT,
        max_buffered_messages=MAX_BUFFERED_MESSAGES,
        max_buffered_chars=MAX_BUFFERED_CHARS,
        owner_user_id=OWNER_USER_ID,
        check_access_permissions=_check_access_permissions,
        truncate_at_sentence=truncate_at_sentence,
        build_memory_text=_build_memory_text,
        extract_forward_info=_extract_forward_info,
        extract_reply_context=_extract_reply_context,
        is_bot_mentioned=is_bot_mentioned,
        should_reply_randomly=should_reply_randomly,
        enqueue_memory_source=enqueue_memory_source,
        release_memory_sources=release_memory_sources,
        abandon_memory_sources=abandon_memory_sources,
        send_llm_request=send_llm_request,
        process_buffered_messages=process_buffered_messages,
        decide_ambient_reply=decide_ambient_reply,
        on_unauthorized_human=_notify_owner_knock,
    )


def _media_runtime() -> media_handlers.MediaRuntime:
    """Snapshot media dependencies while preserving the existing test seams."""
    return media_handlers.MediaRuntime(
        vision_mode=VISION_MODE,
        album_gather_seconds=ALBUM_GATHER_SECONDS,
        max_media_items_in_context=MAX_MEDIA_ITEMS_IN_CONTEXT,
        video_max_duration_sec=VIDEO_MAX_DURATION_SEC,
        video_max_file_size_bytes=VIDEO_MAX_FILE_SIZE_BYTES,
        audio_max_duration_sec=AUDIO_MAX_DURATION_SEC,
        vision_failed_image=VISION_FAILED_IMAGE,
        vision_failed_video=VISION_FAILED_VIDEO,
        check_access_permissions=_check_access_permissions,
        queue_message=queue_message,
        download_media_as_base64=download_media_as_base64,
        download_video_to_file=download_video_to_file,
        download_audio_to_file=download_audio_to_file,
        get_video_duration=get_video_duration,
        describe_image_bytes=describe_image_bytes,
        describe_images=describe_images,
        describe_video=describe_video,
        transcribe_audio=transcribe_audio,
        image_vision_provider=IMAGE_VISION_PROVIDER,
        sticker_vision_provider=STICKER_VISION_PROVIDER,
        describe_document=describe_document,
    )


def _log_message_preview(text: str) -> str:
    """Bound message text written to INFO logs without changing chat content."""
    if len(text) <= LOG_MESSAGE_PREVIEW_CHARS:
        return text
    return f"{text[:LOG_MESSAGE_PREVIEW_CHARS - 3]}..."


def truncate_at_sentence(text: str, max_chars: int) -> str:
    """Обрезает текст по последнему полному предложению, чтобы не ломать мысль."""
    if len(text) <= max_chars:
        return text
    
    truncated = text[:max_chars]
    
    # Ищем последнюю точку, вопросительный или восклицательный знак
    for delimiter in ['. ', '! ', '? ', '.\n', '!\n', '?\n']:
        last_pos = truncated.rfind(delimiter)
        if last_pos > max_chars * 0.6:  # нашли в последних 40%
            return truncated[:last_pos + 1]
    
    # Фоллбэк: ищем запятую
    last_comma = truncated.rfind(', ')
    if last_comma > max_chars * 0.7:
        return truncated[:last_comma] + "..."
    
    # Последний фоллбэк: обрезаем жёстко
    return truncated + "..."


def _build_memory_text(combined_text: str, *, is_forwarded: bool = False) -> str:
    """
    Возвращает только пользовательский текст для долговременной памяти.
    Описания vision-модели намеренно не являются источниками фактов, поэтому
    медиа сюда нельзя передать даже параметром.
    """
    if is_forwarded:
        return ""
    return (combined_text or "").strip()


# ========== ДЕКОРАТОРЫ ДОСТУПА К КОМАНДАМ ==========

def access_required(func):
    """Применяет тот же список доступа, что и к обычным сообщениям.

    Без него команды остаются единственным входом, не проходящим
    `_check_access_permissions`: посторонний может добавить бота в свою группу
    и управлять им, хотя ни одно его сообщение бот не обработает. Отвечать
    отказом нельзя — это подтвердило бы присутствие бота, поэтому молча выходим.
    """
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message is None:
            return

        chat_id = update.effective_chat.id
        user_id = update.effective_user.id
        is_group = update.effective_chat.type in ['group', 'supergroup']

        if not _check_access_permissions(chat_id, user_id, is_group):
            logger.info(
                f"🚫 [dim]Команда от постороннего отклонена "
                f"(chat={chat_id}, user={user_id})[/]"
            )
            return

        return await func(update, context)

    return wrapper


def admin_required(func):
    """
    Декоратор для команд, требующих прав администратора в группах.
    В личных чатах пропускает всех. В группах проверяет ADMIN_MODE.
    """
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message is None:
            return

        chat_id = update.effective_chat.id
        user_id = update.effective_user.id
        is_group = update.effective_chat.type in ['group', 'supergroup']

        # В личных чатах разрешаем всем
        if not is_group:
            return await func(update, context)

        # В группах проверяем ADMIN_MODE
        if ADMIN_MODE:
            try:
                chat_member = await context.bot.get_chat_member(chat_id, user_id)
                is_admin = chat_member.status in ['administrator', 'creator']
            except Exception:
                is_admin = False
            
            if not is_admin:
                await update.message.reply_text("❌ Только администраторы могут использовать эту команду!")
                return
        
        return await func(update, context)
    
    return wrapper


def owner_private_required(func):
    """Allow a sensitive command only from the authenticated owner's DM."""
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message is None:
            return
        user_id = update.effective_user.id
        is_private = update.effective_chat.type == "private"
        if OWNER_USER_ID is None or user_id != OWNER_USER_ID:
            logger.info("🚫 [dim]Owner-команда отклонена (user=%s)[/]", user_id)
            return
        if not is_private:
            await update.message.reply_text("Панель владельца доступна только в личном чате со мной.")
            return
        return await func(update, context)

    return wrapper

@access_required
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return

    user_name = update.effective_user.first_name
    is_group = update.effective_chat.type in ['group', 'supergroup']

    if is_group:
        await update.message.reply_text(
            f"👋 Привет, {user_name}!\n\n"
            f"📌 Как ко мне обращаться:\n"
            f"• Ответить на моё сообщение (reply)\n"
            f"• Написать @{context.bot.username}\n"
            f"• Назвать меня {context.bot.first_name}\n\n"
            f"🎲 Базовый шанс случайного ответа: {state.random_reply_chance}%\n"
            f"Команды:\n"
            f"/clear — очистить историю\n"
            f"/stats — статистика\n"
            f"/ping — проверка живости\n"
            f"/top — лидерборд чата\n"
            f"/summarize — сжатие истории\n"
            f"/random X — изменить шанс случайных ответов"
        )
    else:
        owner_command = (
            "\n/dashboard — панель владельца"
            if update.effective_user.id == OWNER_USER_ID
            else ""
        )
        await update.message.reply_text(
            f"👋 Привет, {user_name}!\n\n"
            f"Команды:\n"
            f"/clear — очистить историю\n"
            f"/stats — статистика\n"
            f"/ping — проверка живости\n"
            f"/top — лидерборд чата\n"
            f"/summarize — сжатие истории"
            f"{owner_command}"
        )

@access_required
@admin_required
async def random_chance(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return

    is_group = update.effective_chat.type in ['group', 'supergroup']
    if not is_group:
        await update.message.reply_text("Эта команда работает только в группах!")
        return

    if not context.args:
        await update.message.reply_text(
            f"Текущий базовый шанс: {state.random_reply_chance}%\n"
            "Фактический шанс зависит от активности чата. Используйте: /random 0-100"
        )
        return

    try:
        new_chance = int(context.args[0])
        if not 0 <= new_chance <= 100:
            await update.message.reply_text("Шанс должен быть от 0 до 100!")
            return

        saved_chance = state.set_random_reply_chance(new_chance)
        await update.message.reply_text(f"✅ Базовый шанс изменён на {saved_chance}%")

    except ValueError:
        await update.message.reply_text("Укажите число от 0 до 100")

async def _discard_pending_buffers(
    key: str, chat_id: int, user_id: int, is_group: bool
) -> int:
    """Отменяет ждущие debounce-буферы чата и хоронит их источники памяти.

    Источники именно хоронятся, а не освобождаются: их текст пользователь
    только что попросил стереть, а брошенный `waiting` заблокировал бы очередь
    памяти этой области.
    """
    # В группе история общая, но буферы — по пользователям: гасим все буферы чата.
    prefix = f"{chat_id}_" if is_group else f"{chat_id}_{user_id}"
    discarded = 0
    source_ids: list[int | None] = []
    async with _buffer_lock:
        for buffer_key in [k for k in message_buffer if k.startswith(prefix)]:
            data = message_buffer.pop(buffer_key)
            task = data.get("task")
            if task is not None:
                task.cancel()
            source_ids.extend(
                message.get("memory_source_id") for message in data.get("messages", [])
            )
            discarded += 1

    # Album gather buffers have not enqueued memory yet — just cancel timers.
    async with _album_lock:
        for album_key in [k for k in _album_buffer if k.startswith(prefix)]:
            data = _album_buffer.pop(album_key)
            task = data.get("task")
            if task is not None:
                task.cancel()
            discarded += 1

    if source_ids:
        abandon_memory_sources(source_ids)
    if discarded:
        logger.info(
            f"🧹 [dim]Сброшено ждущих буферов для '{key}': {discarded}[/]"
        )
    return discarded


@access_required
@admin_required
async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ['group', 'supergroup']
    key = get_history_key(chat_id, not is_group, user_id)

    # Сначала гасим debounce-буфер: иначе его таймер проснётся через несколько
    # секунд, пересоздаст историю из доклирового сообщения и ответит на то, что
    # просили стереть. Делаем это ДО взятия turn-lock — вложенности
    # turn -> _buffer_lock нет больше нигде, и заводить её нельзя.
    await _discard_pending_buffers(key, chat_id, user_id, is_group)

    async with get_turn_lock(key), get_history_lock(key):
        existed = key in histories
        deleted = state.delete_history(key)  # Чистим и в БД
        if deleted:
            histories.pop(key, None)
            state.chat_tokens.pop(key, None)
            state.api_call_count.pop(key, None)

    if not deleted:
        await update.message.reply_text(
            "⚠️ Не удалось очистить историю — она осталась на месте. Попробуйте позже."
        )
        return

    if existed:
        await update.message.reply_text("🧹 История очищена!")
    else:
        await update.message.reply_text("История и так пуста!")


def _format_ping_reply() -> str:
    """Короткий live-check: pong + 1–3 факта из polling_diagnostics."""
    snap = polling_diagnostics.snapshot()
    uptime = (
        f"{snap.uptime_seconds:.0f}s"
        if snap.uptime_seconds is not None
        else "n/a"
    )
    since_update = (
        f"{snap.seconds_since_update:.0f}s"
        if snap.seconds_since_update is not None
        else "never"
    )
    return (
        "pong\n"
        f"uptime={uptime} since_update={since_update} "
        f"updates={snap.updates_seen} pid={snap.pid}"
    )


@access_required
async def ping(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Лёгкая проверка живости: доступ как у /stats, без DM владельцу."""
    if update.message is None:
        return
    await update.message.reply_text(_format_ping_reply())


@access_required
async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ['group', 'supergroup']
    key = get_history_key(chat_id, not is_group, user_id)

    history = histories.get(key, [])
    msg_count = len(history)
    token_count = chat_tokens.get(key, 0)
    chat_type = "группы" if is_group else "личного чата"

    await update.message.reply_text(
        f"📊 Статистика {chat_type}:\n"
        f"Сообщений в истории: {msg_count}\n"
        f"Токенов (с учетом системного промпта): {token_count}/{MAX_CONTEXT_TOKENS}\n"
        f"Вызовов API: {api_call_count.get(key, 0)}\n"
        f"🎲 Базовый шанс случайного ответа: {state.random_reply_chance}%"
    )


@access_required
async def top(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return
    try:
        text = analytics_ui.render_top(update.effective_chat.id)
    except Exception as exc:
        logger.exception("❌ Не удалось построить /top: %s", exc)
        await update.message.reply_text("Статистика временно недоступна.")
        return
    await update.message.reply_text(text)


@owner_private_required
async def dashboard(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        text, keyboard = analytics_ui.render_dashboard()
    except Exception as exc:
        logger.exception("❌ Не удалось построить /dashboard: %s", exc)
        await update.message.reply_text("Панель временно недоступна.")
        return
    await update.message.reply_text(text, reply_markup=keyboard)


@owner_private_required
async def health_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Owner-only live runtime diagnostics report."""
    try:
        snapshot = await health.collect_health_snapshot(
            next_summary_run=next_summary_run
        )
        text = analytics_ui.render_health_report(snapshot)
    except Exception as exc:
        logger.exception("❌ Не удалось собрать /health: %s", exc)
        await update.message.reply_text("Диагностика временно недоступна.")
        return
    await update.message.reply_text(text)


async def dashboard_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if query is None:
        return
    message = query.message
    user_id = query.from_user.id if query.from_user is not None else None
    chat_type = getattr(getattr(message, "chat", None), "type", None)
    if OWNER_USER_ID is None or user_id != OWNER_USER_ID or chat_type != "private":
        await query.answer("Недоступно", show_alert=True)
        return
    page, period = analytics_ui.parse_dashboard_callback(query.data or "")
    try:
        if page == "system":
            health_snapshot = await health.collect_health_snapshot(
                next_summary_run=next_summary_run
            )
            text, keyboard = analytics_ui.render_dashboard(
                page, period, health=health_snapshot
            )
        else:
            text, keyboard = analytics_ui.render_dashboard(page, period)
    except Exception as exc:
        logger.exception("❌ Не удалось обновить /dashboard: %s", exc)
        await query.answer("Статистика временно недоступна", show_alert=True)
        return
    await query.answer()
    try:
        await query.edit_message_text(text=text, reply_markup=keyboard)
    except BadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            raise


def _parse_access_target_args(args: list[str] | None) -> tuple[str, int] | None:
    """Parse ``[user|group] <id>`` arguments for ``/allow`` and ``/deny``."""
    items = [str(item).strip() for item in (args or []) if str(item).strip()]
    if len(items) == 1:
        try:
            target_id = int(items[0])
        except ValueError:
            return None
        if target_id > 0:
            return "user", target_id
        if target_id < 0:
            return "group", target_id
        return None
    if len(items) == 2:
        kind = items[0].lower()
        if kind not in {"user", "group"}:
            return None
        try:
            target_id = int(items[1])
        except ValueError:
            return None
        if kind == "user" and target_id <= 0:
            return None
        if kind == "group" and target_id >= 0:
            return None
        return kind, target_id
    return None


@owner_private_required
async def access_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Display effective user/group allowlists and dynamic SQLite overrides."""
    effective_users = sorted(
        state.get_effective_allowed_users(ALLOWED_USERS, owner_id=OWNER_USER_ID)
    )
    effective_groups = sorted(state.get_effective_allowed_groups(ALLOWED_GROUPS))
    overrides = state.get_allowlist_overrides()

    def _fmt_ids(ids: list[int], *, mark_owner: bool = False) -> str:
        if not ids:
            return "нет"
        parts = []
        for item in ids:
            if mark_owner and OWNER_USER_ID is not None and item == OWNER_USER_ID:
                parts.append(f"{item} (owner)")
            else:
                parts.append(str(item))
        return ", ".join(parts)

    lines = [
        "🔐 Списки доступа",
        "",
        f"Пользователи ({len(effective_users)}): {_fmt_ids(effective_users, mark_owner=True)}",
        f"  +extra: {_fmt_ids(overrides['allowed_users_extra'])}",
        f"  -revoked: {_fmt_ids(overrides['allowed_users_revoked'])}",
        "",
        f"Группы ({len(effective_groups)}): {_fmt_ids(effective_groups)}",
        f"  +extra: {_fmt_ids(overrides['allowed_groups_extra'])}",
        f"  -revoked: {_fmt_ids(overrides['allowed_groups_revoked'])}",
        "",
        "Управление:",
        "/allow [user|group] <id> (или ответом на пересланное сообщение)",
        "/deny [user|group] <id>",
    ]
    await update.message.reply_text("\n".join(lines))


@owner_private_required
async def allow_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Persistently grant access to a user/group by ID or replied forward."""
    args = list(getattr(context, "args", None) or [])
    if not args:
        replied = getattr(update.message, "reply_to_message", None)
        origin = getattr(replied, "forward_origin", None) if replied is not None else None
        if origin is not None:
            sender_user = getattr(origin, "sender_user", None)
            sender_id = getattr(sender_user, "id", None) if sender_user is not None else None
            if isinstance(sender_id, int) and not isinstance(sender_id, bool) and sender_id > 0:
                if not state.allow_user(sender_id):
                    await update.message.reply_text("⚠️ Не удалось сохранить изменения доступа.")
                    return
                sender_name = escape_user_text(
                    " ".join(str(getattr(sender_user, "first_name", None) or "").split())
                )
                suffix = f" ({sender_name})" if sender_name else ""
                await update.message.reply_text(
                    f"✅ Доступ выдан: пользователь {sender_id}{suffix}"
                )
                return
            await update.message.reply_text(
                "❌ Не удалось извлечь ID из пересланного сообщения "
                "(возможно, отправитель скрыл аккаунт). Укажите ID вручную: /allow <id>"
            )
            return
        await update.message.reply_text(
            "Использование: /allow [user|group] <id> или ответьте /allow "
            "на пересланное сообщение пользователя."
        )
        return

    parsed = _parse_access_target_args(args)
    if parsed is None:
        await update.message.reply_text(
            "Некорректные аргументы. Использование: /allow [user|group] <id>"
        )
        return

    kind, target_id = parsed
    saved = state.allow_user(target_id) if kind == "user" else state.allow_group(target_id)
    if not saved:
        await update.message.reply_text("⚠️ Не удалось сохранить изменения доступа.")
        return
    label = "пользователь" if kind == "user" else "группа"
    await update.message.reply_text(f"✅ Доступ выдан: {label} {target_id}")


@owner_private_required
async def deny_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Persistently revoke access from a user or group (never the owner)."""
    args = list(getattr(context, "args", None) or [])
    parsed = _parse_access_target_args(args)
    if parsed is None:
        await update.message.reply_text(
            "Использование: /deny [user|group] <id>"
        )
        return

    kind, target_id = parsed
    if kind == "user" and OWNER_USER_ID is not None and target_id == OWNER_USER_ID:
        await update.message.reply_text("❌ Нельзя отозвать доступ у владельца.")
        return

    saved = (
        state.deny_user(target_id, owner_id=OWNER_USER_ID)
        if kind == "user"
        else state.deny_group(target_id)
    )
    if not saved:
        await update.message.reply_text("⚠️ Не удалось сохранить изменения доступа.")
        return
    label = "пользователь" if kind == "user" else "группа"
    await update.message.reply_text(f"🚫 Доступ отозван: {label} {target_id}")


async def _notify_owner_knock(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Send a rate-limited owner DM when an unauthorized human knocks."""
    chat = getattr(update, "effective_chat", None)
    user = getattr(update, "effective_user", None)
    message = getattr(update, "message", None)
    if chat is None or user is None:
        return
    if getattr(user, "is_bot", False):
        return

    destination = (
        ADMIN_ALERT_CHAT_ID if ADMIN_ALERT_CHAT_ID is not None else OWNER_USER_ID
    )
    if destination is None:
        return
    bot = getattr(context, "bot", None)
    if bot is None or getattr(bot, "send_message", None) is None:
        return

    is_group = getattr(chat, "type", None) in ["group", "supergroup"]
    kind = "group" if is_group else "user"
    target_id = int(chat.id if is_group else user.id)

    now = time.time()
    target_key = (kind, target_id)
    last_sent = _knock_target_last_sent.get(target_key)
    if (
        last_sent is not None
        and (now - last_sent) < KNOCK_PER_TARGET_COOLDOWN_SECONDS
    ):
        return

    cutoff = now - KNOCK_GLOBAL_WINDOW_SECONDS
    _knock_global_timestamps[:] = [ts for ts in _knock_global_timestamps if ts > cutoff]
    if len(_knock_global_timestamps) >= KNOCK_GLOBAL_MAX_PER_WINDOW:
        return

    if len(_knock_target_last_sent) > 1000:
        target_cutoff = now - KNOCK_PER_TARGET_COOLDOWN_SECONDS
        for expired_key in [
            k for k, ts in _knock_target_last_sent.items() if ts <= target_cutoff
        ]:
            _knock_target_last_sent.pop(expired_key, None)

    _knock_target_last_sent[target_key] = now
    _knock_global_timestamps.append(now)

    first_name = " ".join(str(getattr(user, "first_name", None) or "").split())
    last_name = " ".join(str(getattr(user, "last_name", None) or "").split())
    full_name = " ".join(part for part in (first_name, last_name) if part) or "Без имени"
    safe_user_name = escape_user_text(full_name)[:80]
    raw_username = str(getattr(user, "username", None) or "").strip().lstrip("@")
    username_part = f" (@{escape_user_text(raw_username)[:64]})" if raw_username else ""

    raw_preview = ""
    if message is not None:
        raw_preview = (
            getattr(message, "text", None) or getattr(message, "caption", None) or ""
        )
    clean_preview = " ".join(str(raw_preview).split())
    if len(clean_preview) > 200:
        clean_preview = clean_preview[:197] + "..."
    safe_preview = escape_user_text(clean_preview) if clean_preview else "(без текста)"

    if is_group:
        raw_title = (
            " ".join(str(getattr(chat, "title", None) or "").split()) or "Без названия"
        )
        safe_title = escape_user_text(raw_title)[:100]
        text = (
            "🚪 Запрос доступа (группа)\n"
            f"Группа: {safe_title}\n"
            f"Chat ID: {target_id}\n"
            f"Позвал: {safe_user_name}{username_part} (ID: {user.id})\n"
            f"Сообщение: {safe_preview}"
        )
    else:
        text = (
            "🚪 Запрос доступа (личка)\n"
            f"Пользователь: {safe_user_name}{username_part}\n"
            f"User ID: {target_id}\n"
            f"Сообщение: {safe_preview}"
        )

    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "✅ Разрешить",
                    callback_data=f"access:allow:{kind}:{target_id}",
                ),
                InlineKeyboardButton(
                    "🚫 Игнорировать",
                    callback_data=f"access:ignore:{kind}:{target_id}",
                ),
            ]
        ]
    )

    try:
        await asyncio.wait_for(
            bot.send_message(
                chat_id=destination,
                text=text,
                reply_markup=keyboard,
            ),
            timeout=8.0,
        )
    except Exception as exc:
        logger.warning(
            "Не удалось отправить запрос доступа владельцу (chat_id=%s): %s",
            destination,
            exc,
        )


async def access_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle inline Allow/Ignore buttons on owner access knock notifications."""
    query = update.callback_query
    if query is None:
        return
    message = query.message
    user_id = query.from_user.id if query.from_user is not None else None
    chat = getattr(message, "chat", None)
    chat_id = getattr(chat, "id", None)
    chat_type = getattr(chat, "type", None)
    in_owner_dm = chat_type == "private"
    in_alert_chat = (
        ADMIN_ALERT_CHAT_ID is not None and chat_id == ADMIN_ALERT_CHAT_ID
    )
    if (
        OWNER_USER_ID is None
        or user_id != OWNER_USER_ID
        or not (in_owner_dm or in_alert_chat)
    ):
        await query.answer("Недоступно", show_alert=True)
        return

    parts = (query.data or "").split(":")
    if len(parts) != 4 or parts[0] != "access":
        await query.answer("Некорректные данные", show_alert=True)
        return
    action, kind, raw_target_id = parts[1], parts[2], parts[3]
    if action not in {"allow", "ignore"} or kind not in {"user", "group"}:
        await query.answer("Некорректные данные", show_alert=True)
        return
    try:
        target_id = int(raw_target_id)
    except ValueError:
        await query.answer("Некорректные данные", show_alert=True)
        return
    if (kind == "user" and target_id <= 0) or (kind == "group" and target_id >= 0):
        await query.answer("Некорректные данные", show_alert=True)
        return

    kind_label = "пользователь" if kind == "user" else "группа"
    if action == "allow":
        saved = (
            state.allow_user(target_id)
            if kind == "user"
            else state.allow_group(target_id)
        )
        if not saved:
            await query.answer("Не удалось сохранить доступ", show_alert=True)
            return
        await query.answer("Доступ выдан")
        updated_text = f"✅ Доступ выдан: {kind_label} {target_id}"
    else:
        await query.answer("Игнорировано")
        updated_text = f"🚫 Игнорировано: {kind_label} {target_id}"

    try:
        await query.edit_message_text(text=updated_text)
    except BadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            raise

@access_required
@admin_required
async def summarize_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    is_group = update.effective_chat.type in ['group', 'supergroup']
    key = get_history_key(chat_id, not is_group, user_id)

    async with get_turn_lock(key):
        history = histories.get(key)
        # После сжатия всегда 1 резюме + SUMMARY_INTERVAL свежих = SUMMARY_INTERVAL+1.
        # При len <= SUMMARY_INTERVAL+1 либо сжимать нечего, либо длина не уменьшится —
        # не дёргаем DeepSeek впустую.
        min_for_shrink = SUMMARY_INTERVAL + 1
        if not history or len(history) <= min_for_shrink:
            await update.message.reply_text(
                f"📝 История слишком короткая для суммаризации "
                f"(нужно больше {min_for_shrink} сообщений)."
            )
            return

        old_len = len(history)
        status_msg = await update.message.reply_text("📝 Создаю краткое содержание диалога...")

        try:
            new_history = await summarize_history(history, key=key)

            if new_history is history:
                await status_msg.edit_text("❌ Не удалось создать резюме.")
                return

            new_len = len(new_history)
            # Резюме, которое не короче исходника, — не сжатие. Записывать его
            # значит платить за вызов и рапортовать «сжат: 11 → 11».
            if new_len >= old_len:
                await status_msg.edit_text(
                    "❌ Резюме не короче исходной истории — оставила как было."
                )
                logger.warning(
                    f"📝 [yellow]Суммаризация не сократила историю {key}:[/] "
                    f"{old_len} → {new_len}"
                )
                return

            async with get_history_lock(key):
                histories[key] = new_history
                state.chat_tokens.pop(key, None)
                saved = state.save_history(key)
            if not saved:
                await status_msg.edit_text(
                    "⚠️ Резюме создано, но не записалось в БД — после перезапуска "
                    "вернётся прежняя история."
                )
                return

            await status_msg.edit_text(
                f"✅ Диалог сжат: {old_len} → {new_len} сообщений.\n"
                "Суть разговора сохранена, последние реплики остались нетронутыми."
            )
            logger.info(f"📝 Ручная суммаризация: [green]{old_len} → {new_len}[/] сообщений для {key}")

        except Exception as e:
            await status_msg.edit_text(f"❌ Ошибка при суммаризации: {e}")
            logger.error(f"❌ [red]Ошибка ручной суммаризации:[/] {e}")

# ========== ЛОГИКА СКЛЕИВАНИЯ СООБЩЕНИЙ ==========

async def process_buffered_messages(buffer_key: str, update: Update, context: ContextTypes.DEFAULT_TYPE, key: str, is_group: bool, user_id: int, user_name: str, mentioned: bool):
    return await message_queue.process_buffered_messages(
        buffer_key,
        update,
        context,
        key,
        is_group,
        user_id,
        user_name,
        mentioned,
        _queue_runtime(),
    )


def _check_access_permissions(chat_id: int, user_id: int, is_group: bool) -> bool:
    """Проверяет права доступа к боту для пользователя/группы (config + dynamic SQLite)."""
    if OWNER_USER_ID is not None and user_id == OWNER_USER_ID:
        return True
    if is_group:
        effective_groups = state.get_effective_allowed_groups(ALLOWED_GROUPS)
        if ALLOWED_GROUPS or state.allowed_groups_extra:
            return chat_id in effective_groups
        return chat_id not in state.allowed_groups_revoked
    effective_users = state.get_effective_allowed_users(
        ALLOWED_USERS, owner_id=OWNER_USER_ID
    )
    if ALLOWED_USERS or state.allowed_users_extra:
        return user_id in effective_users
    return user_id not in state.allowed_users_revoked


def _extract_forward_info(message) -> str | None:
    """Извлекает информацию о пересылке сообщения."""
    if not message.forward_origin:
        return None

    origin = message.forward_origin
    forward_type = origin.type

    if forward_type == "user":
        sender_name = (
            origin.sender_user.first_name if origin.sender_user else None
        ) or "Unknown user"
        return f"Forwarded from user: {escape_user_text(sender_name)}"
    elif forward_type == "hidden_user":
        sender_name = origin.sender_user_name or "Unknown user"
        return f"Forwarded from: {escape_user_text(sender_name)}"
    elif forward_type == "chat":
        chat_title = (
            origin.sender_chat.title if origin.sender_chat else None
        ) or "Unknown chat"
        return f"Forwarded from chat: {escape_user_text(chat_title)}"
    elif forward_type == "channel":
        chat_title = (
            origin.chat.title if origin.chat else None
        ) or "Unknown channel"
        return f"Forwarded from channel: {escape_user_text(chat_title)}"

    return None


def _extract_reply_context(
    message,
) -> tuple[str | None, str | None, bool, int | None]:
    """Extract the replied-to author and Telegram's exact selected quote."""
    replied = getattr(message, "reply_to_message", None)
    if replied is None:
        return None, None, False, None

    replied_user = getattr(replied, "from_user", None)
    replied_chat = getattr(replied, "sender_chat", None)
    reply_to_name = (
        getattr(replied_user, "first_name", None)
        or getattr(replied_chat, "title", None)
        or "неизвестный автор"
    )

    telegram_quote = getattr(message, "quote", None)
    raw_quote = getattr(telegram_quote, "text", None)
    selected_manually = bool(
        raw_quote and getattr(telegram_quote, "is_manual", False) is True
    )
    if raw_quote:
        raw_reply = raw_quote
        max_chars = 1024
    else:
        raw_reply = (
            getattr(replied, "text", None)
            or getattr(replied, "caption", None)
            or "сообщение без текста"
        )
        max_chars = 80

    reply_to_text = (
        strip_tiktok_urls(raw_reply) or "сообщение без текста"
    )[:max_chars]
    raw_position = getattr(telegram_quote, "position", None)
    quote_position = raw_position if isinstance(raw_position, int) else None
    return reply_to_name, reply_to_text, selected_manually, quote_position


async def queue_message(update: Update, context: ContextTypes.DEFAULT_TYPE,
                        text: str, media_description: str | None = None,
                        media_kind: str | None = None, mention_text: str | None = None,
                        media_images: list[dict] | None = None):
    await message_queue.queue_message(
        update,
        context,
        text,
        media_description,
        media_kind,
        _queue_runtime(),
        mention_text=mention_text,
        media_images=media_images,
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE): 
    if update.message is None:
        return
    
    chat_id = update.effective_chat.id
    chat_type = update.effective_chat.type
    chat_title = update.effective_chat.title or "ЛС"
    user_text = update.message.text or ""
    
    # INFO preview is bounded independently from the content sent to the bot.
    log_text = _log_message_preview(user_text)
    logger.info(f"📨 [[blue]{chat_title} | {chat_id} | {chat_type}[/]] [cyan]{update.effective_user.first_name}[/]: {log_text or '(пусто)'}")

    if update.effective_user.id == context.bot.id:
        return

    await queue_message(update, context, text=user_text)


async def handle_edited_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Apply Telegram edits until the first provider turn freezes history.

    Order: debounce buffer first, then unsent history rows (``provider_sent is
    False``). Rows already marked sent stay frozen — same rule as reactions.
    """
    from berangaria.chat.history_mutations import apply_user_message_edit

    edited = update.edited_message
    if edited is None or edited.from_user is None or edited.chat is None:
        return
    if edited.from_user.id == context.bot.id:
        return

    chat_id = edited.chat.id
    user_id = edited.from_user.id
    is_group = edited.chat.type in ["group", "supergroup"]
    if not _check_access_permissions(chat_id, user_id, is_group):
        return
    new_text = strip_tiktok_urls(edited.text or edited.caption or "")
    buffer_key = f"{chat_id}_{user_id}"

    key = get_history_key(chat_id, not is_group, user_id)
    is_other_bot = bool(getattr(edited.from_user, "is_bot", False))

    def _sync_memory_source() -> None:
        if is_other_bot:
            return
        if new_text.strip():
            state.update_memory_source_text(
                scope=key,
                message_id=edited.message_id,
                text=new_text,
            )
        else:
            state.abandon_memory_source_by_message(
                scope=key,
                message_id=edited.message_id,
            )

    async with _buffer_lock:
        data = message_buffer.get(buffer_key)
        if data:
            for m in data["messages"]:
                if m.get("message_id") == edited.message_id:
                    old_text = m.get("text", "")
                    m["text"] = new_text
                    if "telegram_text" in m:
                        m["telegram_text"] = new_text
                    _sync_memory_source()
                    logger.info(
                        f"✏️ [cyan]Правка в буфере[/] (msg_id={edited.message_id}): "
                        f"'{old_text[:40]}' → '{new_text[:40]}'"
                    )
                    return

    async with get_turn_lock(key), get_history_lock(key):
        history = histories.get(key) or []
        result = apply_user_message_edit(
            history,
            message_id=edited.message_id,
            new_text=new_text,
            is_group=is_group,
        )
        if result == "updated":
            histories[key] = history
            touch_activity(key)
            save_history(key)
            _sync_memory_source()
            logger.info(
                f"✏️ [cyan]Правка в истории[/] (msg_id={edited.message_id}, key={key}): "
                f"→ '{new_text[:40]}'"
            )
        elif result == "frozen":
            logger.info(
                f"✏️ [dim]Правка проигнорирована (история уже у провайдера)[/] "
                f"msg_id={edited.message_id} key={key}"
            )


async def handle_chat_event(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Служебные события группы: смена названия / фото / удаление фото.
    Пишем событие в историю (бот в курсе изменений) и всегда реагируем в характере.
    При смене фото — прогоняем новое фото через vision, чтобы Ber комментировал картинку.
    """
    msg = update.message
    if msg is None or msg.from_user is None:
        return
    if msg.from_user.id == context.bot.id:
        return

    chat_id = msg.chat.id
    user_id = msg.from_user.id
    user_name = msg.from_user.first_name
    is_group = msg.chat.type in ['group', 'supergroup']
    if not is_group:
        return

    if not _check_access_permissions(chat_id, user_id, is_group):
        return

    # Событие означает, что чат не пустует, и отменяет более ранний ambient-кандидат.
    state.record_group_activity(chat_id)

    # Описываем событие
    media_desc = None
    if msg.new_chat_title:
        event_text = f'changed the group name to "{escape_user_text(msg.new_chat_title)}"'
    elif msg.delete_chat_photo:
        event_text = "removed the group photo"
    elif msg.new_chat_photo:
        event_text = "changed the group photo"
        if VISION_MODE:
            try:
                photo = msg.new_chat_photo[-1]  # самый крупный размер
                image_bytes, mime = await download_media_as_base64(
                    photo.file_id, context, return_bytes=True,
                    file_size=getattr(photo, "file_size", None),
                )
                media_desc = await describe_image_bytes(image_bytes, mime, caption="Это новое фото группы.")
            except Exception as e:
                logger.error(f"❌ [red]Не удалось разобрать новое фото группы:[/] {e}")
    else:
        return

    logger.info(f"📢 [magenta]Событие группы[/] [[blue]{msg.chat.title or chat_id}[/]] {user_name}: {event_text}")

    now = now_local()
    timestamp = f"{now.hour:02d}:{now.minute:02d}"

    is_other_bot = bool(getattr(msg.from_user, "is_bot", False))
    if is_other_bot:
        author_kind = "Bot"
    elif OWNER_USER_ID is not None and user_id == OWNER_USER_ID:
        author_kind = "Owner"
    else:
        author_kind = "User"
    safe_user_name = escape_user_text(user_name)
    parts = [
        f"[{author_kind}: {safe_user_name}]",
        f"[Time: {timestamp}]",
        f"[Event: {escape_user_text(event_text)}]",
    ]
    if media_desc:
        parts.append(f"[Image description: {escape_user_text(media_desc)}]")
    content = " ".join(parts)

    key = get_history_key(chat_id, False)

    async with get_turn_lock(key):
        async with get_history_lock(key):
            if key not in histories:
                histories[key] = []
            history = histories[key]
            next_sid = max((m.get("sid", 0) for m in history), default=0) + 1
            msg_date = getattr(msg, "date", None)
            created_at = (
                msg_date.timestamp() if msg_date is not None else time.time()
            )
            history.append(
                {
                    "role": "user",
                    "content": content,
                    "sid": next_sid,
                    "mid": msg.message_id,
                    "created_at": created_at,
                    "is_event": True,
                    "provider_sent": False,
                }
            )
            histories[key] = history
            touch_activity(key)
            state.save_history(key)

        # mentioned=True — событие заметное, реагируем всегда; reply ляжет на служебное сообщение
        await send_llm_request(update, context, key, history, user_name, user_id, True)


def _record_incoming_reaction_change(
    history: list,
    *,
    target_mid: int,
    actor_name: str,
    actor_id: int,
    added: list[str],
    removed: list[str],
) -> bool:
    """Record a reaction without changing an already-rendered prompt prefix."""
    target = next(
        (
            message
            for message in history
            if message.get("role") == "assistant"
            and (
                message.get("mid") == target_mid
                or any(
                    bubble.get("mid") == target_mid
                    for bubble in message.get("telegram_messages", [])
                )
            )
        ),
        None,
    )
    if target is None:
        return False

    # Missing means legacy data. Treat it as already sent: changing such a row
    # could invalidate a provider-side prompt cache created before this field
    # existed.
    bubbles = target.get("telegram_messages", [])
    if target.get("provider_sent", True) is not False:
        raw_quote = next(
            (bubble.get("text") for bubble in bubbles if bubble.get("mid") == target_mid),
            target.get("content"),
        )
        quote = raw_quote.strip() if isinstance(raw_quote, str) else ""
        if len(quote) > 40:
            quote = quote[:40] + "…"
        history.append(
            {
                "role": "event",
                "event_kind": "incoming_reaction",
                "actor_name": actor_name,
                "actor_id": actor_id,
                "target_mid": target_mid,
                "target_excerpt": quote,
                "added": list(added),
                "removed": list(removed),
                "provider_sent": False,
            }
        )
        return True

    incoming = target.setdefault("incoming_reactions", [])
    for emoji in added:
        incoming.append(
            {"from": actor_name, "from_id": actor_id, "emoji": emoji}
        )
    for emoji in removed:
        for index, reaction in enumerate(incoming):
            same_person = (
                reaction.get("from_id") == actor_id
                or (
                    reaction.get("from_id") is None
                    and reaction.get("from") == actor_name
                )
            )
            if same_person and reaction.get("emoji") == emoji:
                incoming.pop(index)
                break
    if not incoming:
        target.pop("incoming_reactions", None)
    return True


async def handle_message_reaction(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Пассивно фиксирует реакции, которые ставят на сообщения САМОГО бота.
    До первой отправки assistant-записи провайдеру дописывает реакцию рядом с
    ней. После отправки не меняет прошлое и добавляет отдельное событие в хвост,
    сохраняя кэшируемый префикс. Обе формы рендерятся только для chat API, мимо
    суммаризации и памяти.
    """
    mr = update.message_reaction
    if mr is None or mr.user is None or mr.chat is None:
        return  # аноним/канал/не тот апдейт — пропускаем (реакции ботов Telegram и так не шлёт)

    chat_id = mr.chat.id
    user_id = mr.user.id
    is_group = mr.chat.type in ['group', 'supergroup']
    if not _check_access_permissions(chat_id, user_id, is_group):
        return
    key = get_history_key(chat_id, not is_group, user_id)

    def _emojis(reaction_tuple):
        return [r.emoji for r in (reaction_tuple or []) if isinstance(r, ReactionTypeEmoji)]

    new_e = _emojis(mr.new_reaction)
    old_e = _emojis(mr.old_reaction)
    added = [e for e in new_e if e not in old_e]
    removed = [e for e in old_e if e not in new_e]
    if not added and not removed:
        return  # изменились только кастом/платные реакции — нам нечего записывать

    if is_group:
        # Даже реакция на человеческую реплику, которую мы не пишем в prompt,
        # означает: сообщение не осталось без внимания.
        state.record_group_activity(chat_id)

    history = histories.get(key)
    if not history:
        return

    name = mr.user.first_name
    async with get_turn_lock(key), get_history_lock(key):
        # История могла быть очищена, пока реакция ждала turn-lock.
        history = histories.get(key)
        if not history:
            return
        changed = _record_incoming_reaction_change(
            history,
            target_mid=mr.message_id,
            actor_name=name,
            actor_id=mr.user.id,
            added=added,
            removed=removed,
        )
        if not changed:
            return
        histories[key] = history
        save_history(key)

    for emoji in added:
        analytics_store.record_event(
            "incoming_reaction_added",
            chat_id=chat_id,
            chat_type=mr.chat.type,
            actor_id=mr.user.id,
            actor_name=name,
            actor_kind="owner" if mr.user.id == OWNER_USER_ID else "user",
            message_id=mr.message_id,
            details={"emoji": emoji},
        )
    for emoji in removed:
        analytics_store.record_event(
            "incoming_reaction_removed",
            chat_id=chat_id,
            chat_type=mr.chat.type,
            actor_id=mr.user.id,
            actor_name=name,
            actor_kind="owner" if mr.user.id == OWNER_USER_ID else "user",
            message_id=mr.message_id,
            details={"emoji": emoji},
        )

    if added:
        logger.info(f"💟 [magenta]Реакция на сообщение бота:[/] {' '.join(added)} от {name}")
    if removed:
        logger.info(f"🚫 [dim]Сняли реакцию с сообщения бота:[/] {' '.join(removed)} ({name})")


def _record_incoming_media_activity(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Сразу отменяет старый ambient-кандидат, пока медиа ещё анализируется."""
    message = update.message
    chat = update.effective_chat
    user = update.effective_user
    if message is None or chat is None or user is None or user.id == context.bot.id:
        return
    is_group = chat.type in ["group", "supergroup"]
    if is_group and _check_access_permissions(chat.id, user.id, True):
        state.record_group_activity(chat.id)


async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _record_incoming_media_activity(update, context)
    await media_handlers.handle_media(update, context, _media_runtime())


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _record_incoming_media_activity(update, context)
    await media_handlers.handle_video(update, context, _media_runtime())


async def handle_sticker(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _record_incoming_media_activity(update, context)
    await media_handlers.handle_sticker(update, context, _media_runtime())


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _record_incoming_media_activity(update, context)
    await media_handlers.handle_voice(update, context, _media_runtime())


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _record_incoming_media_activity(update, context)
    await media_handlers.handle_document(update, context, _media_runtime())


def _format_poll_description(poll) -> str:
    """Format a Telegram Poll into escaped body text for a ``[Poll: ...]`` tag."""
    raw_question = getattr(poll, "question", None) or ""
    question = escape_user_text(" ".join(str(raw_question).split()))
    raw_options = getattr(poll, "options", None) or ()
    rendered_options: list[str] = []
    for idx, option in enumerate(raw_options, 1):
        raw_text = getattr(option, "text", None)
        if raw_text is None and isinstance(option, str):
            raw_text = option
        opt_text = escape_user_text(" ".join(str(raw_text or "").split()))
        if opt_text:
            rendered_options.append(f"{idx}) {opt_text}")
    options_part = ", ".join(rendered_options) if rendered_options else "(нет вариантов)"
    parts = [f'"{question}"', f"Options: {options_part}"]
    flags: list[str] = []
    if getattr(poll, "type", None) == "quiz":
        flags.append("quiz")
    if getattr(poll, "is_anonymous", False):
        flags.append("anonymous")
    if getattr(poll, "allows_multiple_answers", False):
        flags.append("multiple answers")
    if flags:
        parts.append(", ".join(flags))
    return " | ".join(parts)


async def handle_poll(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Passively record Telegram polls in history and ambient context (never memory)."""
    msg = update.message
    chat = update.effective_chat
    user = update.effective_user
    if msg is None or chat is None or user is None:
        return
    if user.id == context.bot.id:
        return

    poll = getattr(msg, "poll", None)
    if poll is None:
        return

    chat_id = chat.id
    user_id = user.id
    is_group = chat.type in ["group", "supergroup"]
    if not _check_access_permissions(chat_id, user_id, is_group):
        return

    poll_description = _format_poll_description(poll)
    chat_title = getattr(chat, "title", None) or "ЛС"
    logger.info(
        "📊 [cyan]Опрос[/] [[blue]%s | %s[/]] [cyan]%s[/]: %s",
        chat_title,
        chat_id,
        user.first_name,
        _log_message_preview(poll_description),
    )
    await queue_message(
        update,
        context,
        text="",
        media_description=poll_description,
        media_kind="poll",
    )


async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """PTB entry for handler/job failures.

    Transient Telegram transport blips arrive as NetworkError whose message is
    often the empty ``httpx.ConnectError:`` string. Those are not application
    bugs — log and move on without owner alerts or /clear spam.
    """
    err = context.error
    polling_path = update is None
    if err is not None:
        polling_diagnostics.mark_error(err)

    if isinstance(err, (NetworkError, TimedOut, httpx.ConnectError, httpx.TimeoutException)):
        logger.warning(
            "Сетевой сбой Telegram/API (игнорируем как transient): %s | %s | polling=%s",
            err,
            polling_diagnostics.format_context(err),
            polling_path,
            exc_info=err,
        )
        return

    # A single Conflict can be a self-inflicted transient race right after a
    # proxy/upstream ReadTimeout. Escalate to owner DM + os._exit(1) only when
    # Conflicts repeat consecutively within the window without a successful
    # poll in between (a real second poller or a wedged duplicate session).
    if isinstance(err, Conflict):
        count, should_escalate = polling_diagnostics.record_conflict()
        if not should_escalate:
            logger.warning(
                "Одиночный Telegram Conflict (%s/%s за %.0fс, вероятно "
                "самоконфликт после ReadTimeout/переподключения; даём polling "
                "восстановиться): %s | %s | polling=%s",
                count,
                polling_diagnostics.CONFLICT_ESCALATION_THRESHOLD,
                polling_diagnostics.CONFLICT_WINDOW_SECONDS,
                err,
                polling_diagnostics.format_context(err),
                polling_path,
            )
            return
        await _exit_on_getupdates_conflict(
            context.bot, err, polling_path=polling_path
        )
        return

    logger.error(
        "❌ [bright_red]Глобальная ошибка:[/] %s | %s | polling=%s",
        err,
        polling_diagnostics.format_context(err),
        polling_path,
        exc_info=err,
    )
    try:
        if update and update.effective_message:
            await update.effective_message.reply_text("Произошла ошибка. Попробуйте /clear.")
    except Exception as e:
        logger.error("❌ [red]Не удалось отправить сообщение об ошибке:[/] %s", e)

    await alerts.notify_owner(
        context.bot,
        category="Unhandled error",
        message=str(err)[:500] if err is not None else "unknown",
        error=err if isinstance(err, BaseException) else None,
    )


_CONFLICT_OWNER_MESSAGE = (
    "Другой getUpdates держит токен бота. Процесс выходит; "
    "Docker должен поднять polling заново."
)


async def _exit_on_getupdates_conflict(bot, err: Conflict, *, polling_path: bool) -> None:
    """Log, notify, then kill the process even if the error-handler task is cancelled.

    PTB schedules ``process_error`` as a task from the polling retry loop. A
    second Conflict (or task cancellation between notify and ``os._exit``)
    must not leave this poller running. ``host=`` in the log/detail is this
    process — who caught HTTP 409 — not the other getUpdates holder.
    """
    ctx = polling_diagnostics.format_context(err)
    logger.critical(
        "Telegram Conflict (другой getUpdates на этом токене): %s | %s | polling=%s "
        "— выходим для рестарта. host= — кто поймал HTTP 409, не держатель другого poll.",
        err,
        ctx,
        polling_path,
        exc_info=err,
    )
    flush_log_handlers()
    try:
        await asyncio.wait_for(
            alerts.notify_owner(
                bot,
                category="Telegram Conflict",
                message=_CONFLICT_OWNER_MESSAGE,
                error=err,
                detail=ctx,
            ),
            timeout=8.0,
        )
        await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        logger.critical("Conflict handler cancelled; всё равно выходим | %s", ctx)
    except Exception:
        logger.exception("Conflict notify не удался; всё равно выходим | %s", ctx)
    finally:
        flush_log_handlers()
        os._exit(1)
