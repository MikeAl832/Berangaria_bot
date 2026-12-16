"""Message normalization, debounce buffering, and turn dispatch."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from telegram import Update
from telegram.ext import ContextTypes

from berangaria.analytics import store as analytics_store
from berangaria.chat.history_rendering import (
    extract_plain_text,
    filter_recent_chat_entries,
    is_summary_entry,
)
from berangaria.chat.turn_outcome import TurnOutcome
from berangaria.config import (
    MEMORY_CONTEXT_MAX_AGE_SECONDS,
    MEMORY_CONTEXT_PREV_MESSAGES,
    RANDOM_REPLY_COOLDOWN,
    RANDOM_REPLY_DECISION_MODE,
)
from berangaria.core import state
from berangaria.core.state import (
    _buffer_lock,
    get_history_key,
    get_history_lock,
    get_turn_lock,
    histories,
    message_buffer,
    touch_activity,
)
from berangaria.core.utils import (
    escape_user_text,
    is_low_signal_user_text,
    now_local,
    strip_tiktok_urls,
)
from berangaria.core.utils import (
    should_reply_randomly as _default_should_reply_randomly,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueueRuntime:
    """Mutable settings and patchable boundaries used by the queue."""

    message_debounce_seconds: float
    max_media_items_in_context: int
    max_buffered_messages: int
    max_buffered_chars: int
    owner_user_id: int | None
    check_access_permissions: Callable[[int, int, bool], bool]
    truncate_at_sentence: Callable[[str, int], str]
    build_memory_text: Callable[..., str]
    extract_forward_info: Callable[[Any], str | None]
    extract_reply_context: Callable[
        [Any], tuple[str | None, str | None, bool, int | None]
    ]
    is_bot_mentioned: Callable[..., tuple[bool, str]]
    should_reply_randomly: Callable[..., bool]
    enqueue_memory_source: Callable[..., int]
    release_memory_sources: Callable[[list[int | None]], Any]
    abandon_memory_sources: Callable[[list[int | None]], Any]
    send_llm_request: Callable[..., Awaitable[TurnOutcome]]
    process_buffered_messages: Callable[..., Awaitable[TurnOutcome]]
    decide_ambient_reply: Callable[..., Awaitable[Any]] | None = None
    on_unauthorized_human: Callable[..., Awaitable[None]] | None = None


def _build_memory_context_snippet(
    key: str,
    buffer_key: str,
    reply_to_name: str | None,
    reply_to_text: str | None,
    *,
    user_name: str,
    max_messages: int,
    current_created_at: float | None = None,
    max_age_seconds: float | None = None,
) -> str:
    """Build a short read-only context snippet for interpreting short user replies."""
    lines: list[str] = []
    seen_texts: set[str] = set()

    if max_messages > 0:
        history = filter_recent_chat_entries(
            histories.get(key) or [],
            current_created_at=current_created_at,
            max_age_seconds=max_age_seconds,
            keep_last=False,
        )
        picked: list[str] = []
        for entry in reversed(history):
            role = entry.get("role")
            if role == "user" and entry.get("author_kind") == "bot":
                continue
            if role == "user":
                raw = extract_plain_text(entry.get("content", ""))
                speaker = entry.get("author_name") or "Собеседник"
            else:
                raw = str(entry.get("content") or "").strip()
                speaker = "Бер"
            clean = " ".join(raw.split())
            if not clean or clean in {"(без текста)", "(сообщение без текста)", "без текста", "сообщение без текста"}:
                continue
            if clean.startswith(
                (
                    "[Image description:",
                    "[Video description:",
                    "[Audio description:",
                    "[Document:",
                    "[Poll:",
                )
            ):
                continue
            picked.append(f"{speaker}: {clean[:220]}")
            seen_texts.add(clean[:220])
            if len(picked) >= max_messages:
                break
        lines.extend(reversed(picked))

    buffered = (message_buffer.get(buffer_key) or {}).get("messages") or []
    for item in buffered[-2:]:
        raw = " ".join(str(item.get("text") or "").split())
        if raw and raw[:220] not in seen_texts:
            lines.append(f"{user_name}: {raw[:220]}")
            seen_texts.add(raw[:220])

    reply_clean = " ".join(str(reply_to_text or "").split())
    if (
        reply_clean
        and reply_clean not in {"сообщение без текста", "(сообщение без текста)"}
        and not reply_clean.startswith(
            (
                "[Image description",
                "[Video description",
                "[Audio description",
                "[Document:",
                "[Poll:",
            )
        )
        and reply_clean[:220] not in seen_texts
    ):
        target_name = (reply_to_name or "сообщение").strip()
        lines.insert(0, f"[Ответ на {target_name}]: {reply_clean[:220]}")

    if not lines:
        return ""
    result = "\n".join(lines)
    if len(result) > 600:
        result = result[-600:]
    return result.strip()


async def process_buffered_messages(
    buffer_key: str,
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    key: str,
    is_group: bool,
    user_id: int,
    user_name: str,
    mentioned: bool,
    runtime: QueueRuntime,
) -> TurnOutcome:
    """Commit one debounce buffer to history and optionally run an LLM turn."""
    async with _buffer_lock:
        data = message_buffer.get(buffer_key)
        if not data:
            return TurnOutcome.SILENT
        messages = data["messages"]
        del message_buffer[buffer_key]

    first_msg = messages[0]
    timestamp = first_msg["timestamp"]
    author_kind = first_msg.get("author_kind") or "User"
    if author_kind not in ("User", "Owner", "Bot"):
        author_kind = "User"
    safe_user_name = escape_user_text(user_name)
    message_parts = [f"[{author_kind}: {safe_user_name}] [Time: {timestamp}]"]

    forward_infos: list[str] = []
    reply_entries: list[tuple[str, str, bool]] = []
    reply_messages: list[dict] = []
    for message in messages:
        info = message.get("forward_info")
        if info and info not in forward_infos:
            forward_infos.append(info)
        if message.get("reply_to_name"):
            reply_messages.append(message)
            reply_entry = (
                message["reply_to_name"],
                message.get("reply_to_text") or "",
                bool(message.get("reply_quote_selected")),
            )
            if reply_entry not in reply_entries:
                reply_entries.append(reply_entry)

    for info in forward_infos:
        message_parts.append(f"[{escape_user_text(info)}]")
    for raw_reply_name, raw_reply_text, is_selected in reply_entries:
        reply_to_name = escape_user_text(raw_reply_name)
        reply_to_text = escape_user_text(raw_reply_text)
        quote_tag = "Selected quote" if is_selected else "Quoted message"
        message_parts.append(f"[Reply to: {reply_to_name}]")
        message_parts.append(f"[{quote_tag}: {reply_to_text}]")

    has_mixed_forwards = (
        len(messages) > 1
        and bool(forward_infos)
        and len({message.get("forward_info") or "" for message in messages}) > 1
    )
    has_multiple_replies = len(messages) > 1 and len(reply_entries) > 1

    combined_text = "\n".join(
        message["text"] for message in messages if message.get("text")
    )
    if combined_text:
        if has_mixed_forwards or has_multiple_replies:
            rendered_lines: list[str] = []
            for message in messages:
                raw_text = message.get("text") or ""
                if not raw_text:
                    continue
                line_prefixes: list[str] = []
                if has_mixed_forwards and message.get("forward_info"):
                    line_prefixes.append(
                        f"({escape_user_text(message['forward_info'])})"
                    )
                if has_multiple_replies and message.get("reply_to_name"):
                    quote_tag = (
                        "Selected quote"
                        if message.get("reply_quote_selected")
                        else "Quoted message"
                    )
                    reply_to_name = escape_user_text(message["reply_to_name"])
                    reply_to_text = escape_user_text(message.get("reply_to_text") or "")
                    line_prefixes.append(
                        f"(Reply to: {reply_to_name}; {quote_tag}: {reply_to_text})"
                    )
                safe_text = escape_user_text(raw_text)
                if line_prefixes:
                    rendered_lines.append(f"{' '.join(line_prefixes)} {safe_text}")
                else:
                    rendered_lines.append(safe_text)
            rendered_body = "\n".join(rendered_lines)
        else:
            rendered_body = escape_user_text(combined_text)
        message_parts.append(f"[Message: {rendered_body}]")
    else:
        empty_label = "сообщение без текста" if is_group else "без текста"
        message_parts.append(f"[Message: ({empty_label})]")

    default_description_chars = 1500
    document_description_chars = 12500
    media_items = [
        (message.get("media_kind", "image"), message["media_description"])
        for message in messages
        if message.get("media_description")
    ]
    for kind, description in media_items[: runtime.max_media_items_in_context]:
        if kind == "video":
            tag = "Video description"
            item_max_chars = default_description_chars
        elif kind == "audio":
            tag = "Audio description"
            item_max_chars = default_description_chars
        elif kind == "document":
            tag = "Document"
            item_max_chars = document_description_chars
        elif kind == "poll":
            tag = "Poll"
            item_max_chars = default_description_chars
        else:
            tag = "Image description"
            item_max_chars = default_description_chars
        description = runtime.truncate_at_sentence(description, item_max_chars)
        message_parts.append(f"[{tag}: {escape_user_text(description)}]")
    if len(media_items) > runtime.max_media_items_in_context:
        overflow = len(media_items) - runtime.max_media_items_in_context
        message_parts.append(f"[+{overflow} more media items]")

    combined_images: list[dict] = []
    for message in messages:
        for img_ref in message.get("media_images") or []:
            if isinstance(img_ref, dict) and img_ref.get("id"):
                combined_images.append(img_ref)
    combined_images = combined_images[: runtime.max_media_items_in_context]

    message_content = " ".join(message_parts)
    # The lock order is an invariant: whole turn first, short history mutation second.
    chat_id = update.effective_chat.id
    activity_token = messages[-1].get("group_activity_token")
    current_created_at = messages[-1].get("created_at")
    turn_lock = get_turn_lock(key)
    await turn_lock.acquire()
    holds_turn_lock = True
    try:
        async with get_history_lock(key):
            if key not in histories:
                histories[key] = []
            history = histories[key]
            previous_history = list(history)
            next_sid = max(
                (message.get("sid", 0) for message in history), default=0
            ) + 1
            last_mid = messages[-1].get("message_id")
            entry = {
                "role": "user",
                "content": message_content,
                "sid": next_sid,
                "mid": last_mid,
                "author_id": user_id,
                "author_name": user_name,
                "author_kind": author_kind.lower(),
                "created_at": first_msg.get("created_at"),
                "provider_sent": False,
            }
            if combined_images:
                entry["media_images"] = combined_images
            telegram_messages = [
                {
                    "mid": message.get("message_id"),
                    "text": message.get("telegram_text") or "",
                }
                for message in messages
                if message.get("message_id") is not None
            ]
            if telegram_messages:
                entry["telegram_messages"] = telegram_messages
            primary_reply = next(
                (m for m in reversed(reply_messages) if m.get("reply_quote_selected")),
                reply_messages[-1] if reply_messages else None,
            )
            if primary_reply is not None:
                entry["reply_context"] = {
                    "target_name": primary_reply["reply_to_name"],
                    "text": primary_reply.get("reply_to_text") or "",
                    "is_manual": bool(primary_reply.get("reply_quote_selected")),
                    "position": primary_reply.get("reply_quote_position"),
                }
            history.append(entry)
            histories[key] = history
            history_with_current = list(history)
            touch_activity(key)
            state.save_history(key)

        if not mentioned:
            if author_kind == "Bot":
                logger.debug(
                    "🤫 [dim]Ambient пропущен (сообщение другого бота):[/] %s (ключ=%s)",
                    user_name,
                    key,
                )
                return TurnOutcome.SILENT

            # Не тратим вероятность/cooldown на мусорную реплику: этот gate
            # должен сработать раньше случайного выбора и тем более LLM-вызова.
            if not media_items and not combined_images and is_low_signal_user_text(combined_text):
                logger.info(
                    "🤫 [dim]Ambient пропущен (low-signal):[/] %r (ключ=%s)",
                    (combined_text or "")[:60],
                    key,
                )
                return TurnOutcome.SILENT

            use_decision_ambient = (
                is_group
                and RANDOM_REPLY_DECISION_MODE != "off"
                and runtime.decide_ambient_reply is not None
                and runtime.should_reply_randomly is _default_should_reply_randomly
            )
            if use_decision_ambient:
                if state.random_reply_chance <= 0:
                    return TurnOutcome.SILENT
                if not state.is_latest_group_activity(chat_id, activity_token):
                    return TurnOutcome.SILENT
                if (
                    time.monotonic() - state.random_reply_cooldown.get(chat_id, 0)
                    < RANDOM_REPLY_COOLDOWN
                ):
                    return TurnOutcome.SILENT

                # Не держим turn_lock на сетевом запросе в Gemini Decisions.
                turn_lock.release()
                holds_turn_lock = False
                decision = await runtime.decide_ambient_reply(
                    chat_id=chat_id,
                    activity_token=activity_token,
                    previous_history=previous_history,
                    history_with_current=history_with_current,
                    current_created_at=current_created_at,
                )
                if not decision or not decision.should_reply:
                    return TurnOutcome.SILENT

                await turn_lock.acquire()
                holds_turn_lock = True
                if not state.is_latest_group_activity(chat_id, activity_token):
                    logger.debug(
                        "🤫 Ambient отменён после оценки: появилась новая активность (chat=%s)",
                        chat_id,
                    )
                    return TurnOutcome.SILENT
                now_mono = time.monotonic()
                if (
                    now_mono - state.random_reply_cooldown.get(chat_id, 0)
                    < RANDOM_REPLY_COOLDOWN
                ):
                    return TurnOutcome.SILENT
                history = histories.get(key) or []
                if not history:
                    return TurnOutcome.SILENT
                state.random_reply_cooldown[chat_id] = now_mono
            else:
                activity_history = [
                    entry
                    for entry in previous_history
                    if not is_summary_entry(entry)
                ]
                if not runtime.should_reply_randomly(
                    chat_id,
                    activity_token,
                    activity_history,
                    current_created_at,
                ):
                    return TurnOutcome.SILENT

        outcome = await runtime.send_llm_request(
            update, context, key, history, user_name, user_id, mentioned
        )
        if is_group and mentioned and outcome is TurnOutcome.DELIVERED:
            # Только подтверждённый LLM-ход означает, что Бер действительно
            # «зашла в чат». Ошибка до доставки не включает presence boost.
            state.mark_bot_present(chat_id)
        return outcome
    finally:
        if holds_turn_lock:
            turn_lock.release()


async def queue_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text: str,
    media_description: str | None,
    media_kind: str | None,
    runtime: QueueRuntime,
    mention_text: str | None = None,
    media_images: list[dict] | None = None,
) -> None:
    """Normalize one user update and append it to the debounce buffer."""
    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    user_name = update.effective_user.first_name or "bot"
    is_other_bot = bool(getattr(update.effective_user, "is_bot", False))
    is_group = update.effective_chat.type in ["group", "supergroup"]
    key = get_history_key(chat_id, not is_group, user_id)
    buffer_key = f"{chat_id}_{user_id}"

    if not runtime.check_access_permissions(chat_id, user_id, is_group):
        if not is_other_bot:
            should_knock = not is_group
            if is_group and runtime.on_unauthorized_human is not None:
                try:
                    if mention_text:
                        should_knock, _ = runtime.is_bot_mentioned(
                            update, context, mention_text
                        )
                    else:
                        should_knock, _ = runtime.is_bot_mentioned(update, context)
                except Exception:
                    should_knock = False
            if should_knock and runtime.on_unauthorized_human is not None:
                try:
                    await runtime.on_unauthorized_human(update, context)
                except Exception as exc:
                    logger.warning(
                        "Не удалось отправить запрос доступа владельцу: %s", exc
                    )
            if not is_group:
                await update.message.reply_text("Не разговариваю с незнакомцами.")
        return

    original_text = text or ""
    text = strip_tiktok_urls(original_text)
    now = now_local()
    timestamp = f"{now.hour:02d}:{now.minute:02d}"
    (
        reply_to_name,
        reply_to_text,
        reply_quote_selected,
        reply_quote_position,
    ) = runtime.extract_reply_context(update.message)
    forward_info = runtime.extract_forward_info(update.message)

    if mention_text:
        mentioned, _ = runtime.is_bot_mentioned(update, context, mention_text)
    else:
        mentioned, _ = runtime.is_bot_mentioned(update, context)
    if not is_group:
        mentioned = True

    group_activity_token = (
        state.record_group_activity(chat_id) if is_group else None
    )

    if is_other_bot:
        author_kind = "Bot"
        actor_kind = "bot"
    elif user_id == runtime.owner_user_id:
        author_kind = "Owner"
        actor_kind = "owner"
    else:
        author_kind = "User"
        actor_kind = "user"

    msg_data = {
        "text": text,
        "telegram_text": text,
        "media_description": media_description,
        "media_kind": media_kind,
        "media_images": list(media_images or []),
        "timestamp": timestamp,
        "reply_to_name": reply_to_name,
        "reply_to_text": reply_to_text,
        "reply_quote_selected": reply_quote_selected,
        "reply_quote_position": reply_quote_position,
        "forward_info": forward_info,
        "message_id": update.message.message_id,
        "created_at": (
            update.message.date.timestamp()
            if getattr(update.message, "date", None) is not None
            else time.time()
        ),
        "author_kind": author_kind,
        "group_activity_token": group_activity_token,
    }
    memory_text = (
        ""
        if is_other_bot
        else runtime.build_memory_text(
            original_text, is_forwarded=forward_info is not None
        )
    )
    memory_source_id = None
    if memory_text:
        memory_context_text = _build_memory_context_snippet(
            key,
            buffer_key,
            reply_to_name,
            reply_to_text,
            user_name=user_name,
            max_messages=MEMORY_CONTEXT_PREV_MESSAGES,
            current_created_at=msg_data["created_at"],
            max_age_seconds=MEMORY_CONTEXT_MAX_AGE_SECONDS,
        )
        memory_source_id = runtime.enqueue_memory_source(
            scope=key,
            text=memory_text,
            author_name=user_name,
            author_id=str(user_id),
            message_id=update.message.message_id,
            created_at=msg_data["created_at"],
            ready=False,
            context_text=memory_context_text,
        )
    msg_data["memory_source_id"] = memory_source_id

    if original_text or media_description:
        analytics_store.record_event(
            "user_message",
            chat_id=chat_id,
            chat_type=update.effective_chat.type,
            actor_id=user_id,
            actor_name=user_name,
            actor_kind=actor_kind,
            message_id=update.message.message_id,
            occurred_at=msg_data["created_at"],
            details={"media_kind": media_kind} if media_kind else None,
        )

    if not text and not media_description:
        runtime.release_memory_sources([memory_source_id])
        return
    await enqueue_buffered(
        buffer_key=buffer_key,
        msg_data=msg_data,
        update=update,
        context=context,
        key=key,
        is_group=is_group,
        user_id=user_id,
        user_name=user_name,
        mentioned=mentioned,
        runtime=runtime,
    )


async def enqueue_buffered(
    *,
    buffer_key: str,
    msg_data: dict,
    update,
    context: ContextTypes.DEFAULT_TYPE,
    key: str,
    is_group: bool,
    user_id: int,
    user_name: str,
    mentioned: bool,
    runtime: QueueRuntime,
) -> None:
    """Atomically append to a debounce buffer and schedule its flush."""

    async def wait_and_process(debounce: float | None = None):
        source_ids: list[int | None] = []
        outcome = TurnOutcome.FAILED
        try:
            await asyncio.sleep(
                runtime.message_debounce_seconds if debounce is None else debounce
            )
            data = message_buffer.get(buffer_key)
            if data:
                source_ids = [
                    message.get("memory_source_id")
                    for message in list(data["messages"])
                ]
                outcome = await runtime.process_buffered_messages(
                    buffer_key,
                    update,
                    context,
                    key,
                    is_group,
                    user_id,
                    user_name,
                    data["mentioned"],
                )
        except asyncio.CancelledError:
            pass
        except Exception:
            runtime.abandon_memory_sources(source_ids)
            raise
        else:
            if outcome in (TurnOutcome.DELIVERED, TurnOutcome.SILENT):
                runtime.release_memory_sources(source_ids)
            else:
                runtime.abandon_memory_sources(source_ids)

    async with _buffer_lock:
        if buffer_key in message_buffer:
            message_buffer[buffer_key]["task"].cancel()
            message_buffer[buffer_key]["messages"].append(msg_data)
            if mentioned:
                message_buffer[buffer_key]["mentioned"] = True

            buffered = message_buffer[buffer_key]["messages"]
            buffered_chars = sum(
                len(item.get("text") or "") for item in buffered
            )
            if (
                len(buffered) >= runtime.max_buffered_messages
                or buffered_chars >= runtime.max_buffered_chars
            ):
                logger.info(
                    "📦 [dim]Буфер '%s' достиг бюджета (%s сообщ., %s симв.) — флашим[/]",
                    buffer_key,
                    len(buffered),
                    buffered_chars,
                )
                message_buffer[buffer_key]["task"] = asyncio.create_task(
                    wait_and_process(debounce=0)
                )
                return
        else:
            message_buffer[buffer_key] = {
                "messages": [msg_data],
                "mentioned": mentioned,
            }
        message_buffer[buffer_key]["task"] = asyncio.create_task(
            wait_and_process()
        )
