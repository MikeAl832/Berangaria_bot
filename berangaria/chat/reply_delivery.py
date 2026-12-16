"""Telegram delivery of final model replies and multi-message bursts."""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from telegram import ReplyParameters
from telegram.error import BadRequest

from berangaria.chat.chat_actions import effective_message_thread_id
from berangaria.chat.outgoing_message import DeliveredMessage, OutgoingMessage
from berangaria.chat.reply_formatting import (
    markdown_to_html,
    split_for_telegram,
    strip_markdown,
)

logger = logging.getLogger(__name__)


class ReplyDeliveryError(RuntimeError):
    """Telegram did not confirm final delivery, so the turn cannot commit."""


@dataclass(frozen=True)
class DeliveryRuntime:
    """Per-turn objects and patchable formatting boundaries."""

    update: Any
    context: Any
    clean_reply: Callable[[str], str]
    is_parse_error: Callable[[BaseException], bool]
    multi_message_delay_seconds: Callable[..., float]


async def _send_typing_action(update: Any, thread_id: int | None) -> None:
    """Best-effort typing indicator between bubbles, scoped to forum topics."""
    kwargs: dict[str, Any] = {"action": "typing"}
    if thread_id is not None:
        kwargs["message_thread_id"] = thread_id
    try:
        await update.message.chat.send_action(**kwargs)
    except Exception:
        pass


async def delete_turn_status(turn: Any) -> None:
    """Best-effort removal of the transient tool/stream status message."""
    if turn.status_message is None:
        return
    try:
        await turn.status_message.delete()
    except Exception:
        pass
    finally:
        turn.status_message = None
        turn.status_text = None


def _is_quote_rejected_error(error: BaseException) -> bool:
    """True when Telegram rejects an exact reply quote."""
    error_text = str(error).lower()
    return any(
        marker in error_text
        for marker in ("quote not found", "reply quote", "quoted part")
    )


async def deliver(
    text: str,
    target_mid: int | None,
    status_message: Any,
    runtime: DeliveryRuntime,
    *,
    quote: str | None = None,
    quote_position: int | None = None,
) -> int | None:
    """Deliver one final reply, returning the first Telegram message ID."""
    update = runtime.update
    context = runtime.context
    reply_html = markdown_to_html(text)
    reply_plain = strip_markdown(text)
    chat_id = update.effective_chat.id
    thread_id = effective_message_thread_id(update.message)

    if status_message is not None:
        if (
            target_mid == update.message.message_id
            and quote is None
            and len(reply_html) <= 4096
        ):
            try:
                await status_message.edit_text(reply_html, parse_mode="HTML")
                return status_message.message_id
            except BadRequest as error:
                if "message is not modified" in str(error).lower():
                    return status_message.message_id
                logger.warning(
                    "⚠️ [yellow]Правка статуса с HTML не прошла:[/] %s",
                    error,
                )
            except Exception as error:
                logger.error(
                    "❌ [red]Правка статуса оборвалась неоднозначно:[/] %s",
                    error,
                )
                raise ReplyDeliveryError(
                    "Telegram не подтвердил правку статусного сообщения"
                ) from error
        try:
            await status_message.delete()
        except Exception:
            pass

    async def send_raw(
        body: str,
        html: bool,
        reply_mid: int | None,
        *,
        with_quote: bool,
    ) -> int:
        kwargs = {"chat_id": chat_id, "text": body}
        if thread_id is not None:
            kwargs["message_thread_id"] = thread_id
        if reply_mid is not None:
            if with_quote and quote:
                kwargs["reply_parameters"] = ReplyParameters(
                    message_id=reply_mid,
                    allow_sending_without_reply=True,
                    quote=quote,
                    quote_position=quote_position,
                )
            else:
                kwargs["reply_to_message_id"] = reply_mid
                kwargs["allow_sending_without_reply"] = True
        if html:
            kwargs["parse_mode"] = "HTML"
        sent = await context.bot.send_message(**kwargs)
        return sent.message_id

    async def send_with_quote_fallback(
        body: str,
        html: bool,
        reply_mid: int | None,
    ) -> int:
        try:
            return await send_raw(body, html, reply_mid, with_quote=True)
        except BadRequest as error:
            if not quote or not _is_quote_rejected_error(error):
                raise
            logger.warning(
                "⚠️ [yellow]Telegram отклонил точную цитату; "
                "повторяю обычным reply:[/] %s",
                error,
            )
            return await send_raw(body, html, reply_mid, with_quote=False)

    if len(reply_html) <= 4096:
        try:
            return await send_with_quote_fallback(reply_html, True, target_mid)
        except BadRequest as error:
            if not runtime.is_parse_error(error):
                raise
            logger.warning(
                "⚠️ [yellow]HTML не распарсился, отправляю как текст:[/] %s",
                error,
            )
            return await send_with_quote_fallback(reply_plain, False, target_mid)

    first_mid = None
    for chunk in split_for_telegram(reply_plain):
        reply_mid = target_mid if first_mid is None else None
        try:
            sent_mid = await send_with_quote_fallback(chunk, False, reply_mid)
        except Exception as error:
            if first_mid is None:
                raise
            logger.error(
                "❌ [red]Длинный ответ оборвался после первого чанка:[/] %s",
                error,
            )
            return first_mid
        if first_mid is None:
            first_mid = sent_mid
    return first_mid


async def deliver_addressed(
    messages: list[OutgoingMessage],
    status_message: Any,
    runtime: DeliveryRuntime,
) -> list[DeliveredMessage]:
    """Send validated bubbles to their own targets, retaining confirmed receipts.

    Cleanup and target resolution belong to the caller. Validate the entire batch
    before deleting a status or sending anything; never split an addressed bubble.
    A model-chosen target is already validated against known chat messages, so a
    missing Telegram message only costs the reply link, not the reply itself.
    """
    if not messages:
        raise ValueError("At least one outgoing message is required")
    prepared = []
    for message in messages:
        text = message.text
        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise ValueError("Outgoing text must contain 1–4096 characters")
        reply_html = markdown_to_html(text)
        reply_plain = strip_markdown(text)
        if not reply_plain.strip() or len(reply_plain) > 4096:
            raise ValueError("Rendered outgoing text must contain 1–4096 characters")
        prepared.append((message, reply_html, reply_plain))

    if status_message is not None:
        try:
            await status_message.delete()
        except Exception:
            pass

    update = runtime.update
    chat_id = update.effective_chat.id
    thread_id = effective_message_thread_id(update.message)
    delivered: list[DeliveredMessage] = []
    slept_total = 0.0

    for message, reply_html, reply_plain in prepared:
        try:
            if delivered:
                delay = runtime.multi_message_delay_seconds(
                    message.text,
                    prev_text=delivered[-1].text,
                    slept_total=slept_total,
                )
                if delay > 0:
                    await _send_typing_action(update, thread_id)
                    await asyncio.sleep(delay)
                    slept_total += delay

            use_html = len(reply_html) <= 4096
            use_quote = bool(message.reply_mid is not None and message.quote)

            async def send_bubble(
                body: str,
                html: bool,
                *,
                with_quote: bool,
                msg: OutgoingMessage = message,
            ):
                kwargs: dict[str, Any] = {"chat_id": chat_id, "text": body}
                if thread_id is not None:
                    kwargs["message_thread_id"] = thread_id
                if msg.reply_mid is not None:
                    if with_quote and msg.quote:
                        kwargs["reply_parameters"] = ReplyParameters(
                            message_id=msg.reply_mid,
                            allow_sending_without_reply=True,
                            quote=msg.quote,
                            quote_position=msg.quote_position,
                        )
                    else:
                        kwargs["reply_to_message_id"] = msg.reply_mid
                        # Telegram drops the link instead of failing if the target is
                        # gone: a deleted message must not cost the whole reply.
                        kwargs["allow_sending_without_reply"] = True
                if html:
                    kwargs["parse_mode"] = "HTML"
                return await runtime.context.bot.send_message(**kwargs)

            async def send_bubble_with_quote_fallback(body: str, html: bool):
                nonlocal use_quote
                try:
                    return await send_bubble(body, html, with_quote=use_quote)
                except BadRequest as error:
                    if not use_quote or not _is_quote_rejected_error(error):
                        raise
                    logger.warning(
                        "Addressed reply quote rejected; retrying plain reply: %s",
                        error,
                    )
                    use_quote = False
                    return await send_bubble(body, html, with_quote=False)

            try:
                sent = await send_bubble_with_quote_fallback(
                    reply_html if use_html else reply_plain,
                    use_html,
                )
            except BadRequest as error:
                if not use_html or not runtime.is_parse_error(error):
                    raise
                logger.warning("Addressed HTML rejected; sending plain text: %s", error)
                sent = await send_bubble_with_quote_fallback(reply_plain, False)
            delivered.append(
                DeliveredMessage(
                    text=message.text,
                    message_id=sent.message_id,
                    reply_mid=message.reply_mid,
                    reply_sid=message.reply_sid,
                )
            )
        except Exception as error:
            if not delivered:
                raise
            logger.error(
                "Addressed delivery stopped after %s confirmed messages: %s",
                len(delivered),
                error,
            )
            return delivered

    return delivered


async def deliver_multi(
    messages: list[str],
    target_mid: int | None,
    status_message: Any,
    runtime: DeliveryRuntime,
    *,
    target_sid: int | None = None,
) -> list[DeliveredMessage]:
    """Deliver a short bubble sequence, preserving confirmed partial delivery."""
    update = runtime.update
    context = runtime.context
    cleaned: list[str] = []
    for raw in messages or []:
        try:
            piece = runtime.clean_reply(raw)
        except Exception:
            piece = (raw or "").strip()
        if piece:
            cleaned.append(piece)

    if not cleaned:
        if status_message is not None:
            try:
                await status_message.delete()
            except Exception:
                pass
        return []
    if len(cleaned) == 1:
        message_id = await deliver(
            cleaned[0], target_mid, status_message, runtime
        )
        if message_id is None:
            return []
        return [
            DeliveredMessage(
                text=cleaned[0],
                message_id=message_id,
                reply_mid=target_mid,
                reply_sid=target_sid if target_mid is not None else None,
            )
        ]

    if status_message is not None:
        try:
            await status_message.delete()
        except Exception:
            pass

    chat_id = update.effective_chat.id
    thread_id = effective_message_thread_id(update.message)
    delivered: list[DeliveredMessage] = []
    slept_total = 0.0

    for index, text in enumerate(cleaned):
        if index > 0:
            delay = runtime.multi_message_delay_seconds(
                text,
                prev_text=delivered[-1].text,
                slept_total=slept_total,
            )
            if delay > 0:
                await _send_typing_action(update, thread_id)
                await asyncio.sleep(delay)
                slept_total += delay

        reply_html = markdown_to_html(text)
        reply_plain = strip_markdown(text)
        use_html = len(reply_html) <= 4096
        body = reply_html if use_html else reply_plain

        is_first_bubble = not delivered

        async def send_message(body: str, html: bool, *, attach_reply: bool = is_first_bubble):
            kwargs = {"chat_id": chat_id, "text": body}
            if thread_id is not None:
                kwargs["message_thread_id"] = thread_id
            if attach_reply and target_mid is not None:
                kwargs["reply_to_message_id"] = target_mid
                kwargs["allow_sending_without_reply"] = True
            if html:
                kwargs["parse_mode"] = "HTML"
            return await context.bot.send_message(**kwargs)

        try:
            try:
                sent = await send_message(body, use_html)
            except BadRequest as error:
                if use_html and runtime.is_parse_error(error):
                    logger.warning(
                        "⚠️ [yellow]HTML multi-bubble не распарсился, plain:[/] %s",
                        error,
                    )
                    sent = await send_message(reply_plain, False)
                else:
                    raise
        except Exception as error:
            if not delivered:
                raise
            logger.error(
                "❌ [red]Серия сообщений оборвалась после %s:[/] %s",
                len(delivered),
                error,
            )
            return delivered

        delivered.append(
            DeliveredMessage(
                text=text,
                message_id=sent.message_id,
                reply_mid=target_mid if is_first_bubble else None,
                reply_sid=(
                    target_sid
                    if is_first_bubble and target_mid is not None
                    else None
                ),
            )
        )

    return delivered
