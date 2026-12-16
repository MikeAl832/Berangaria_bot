import asyncio
import copy
import hashlib
import json
import logging
import random
import sqlite3
import ssl
from contextlib import asynccontextmanager

import httpx
from telegram import Update
from telegram.ext import ContextTypes

from berangaria.analytics import store as analytics_store
from berangaria.chat import (
    assistant_turn,
    completion_transport,
    llm_diagnostics,
    memory_context,
    reply_delivery,
    summarization,
)
from berangaria.chat.chat_actions import (
    ChatActionHeartbeat,
    effective_message_thread_id,
)
from berangaria.chat.history_rendering import (
    build_sid_map as _build_sid_map,
)
from berangaria.chat.history_rendering import (
    extract_plain_text as _extract_plain_text,
)
from berangaria.chat.history_rendering import (
    render_history_for_api as _render_history_for_api,
)
from berangaria.chat.outgoing_message import DeliveredMessage, OutgoingMessage
from berangaria.chat.reply_formatting import (
    clean_reply as _clean_reply,
)
from berangaria.chat.reply_formatting import (
    is_parse_error as _is_parse_error,
)
from berangaria.chat.reply_formatting import (
    split_conversational_bubbles as _split_conversational_bubbles,
)
from berangaria.chat.streaming import (
    _safe_error_value,
    stream_chat_completion,
)
from berangaria.chat.turn_outcome import TurnOutcome
from berangaria.config import (
    CHAT_API_URL,
    CHAT_PROVIDER,
    FULL_DEBUG_LOGS,
    GENERATION_PARAMS,
    IMAGE_VISION_PROVIDER,
    MAX_API_RETRIES,
    MAX_CONTEXT_TOKENS,
    MAX_REPLY_TOKENS,
    MAX_TOOL_ROUNDS,
    MEMORY_MAX_CHARS,
    MEMORY_MIN_SCORE,
    MEMORY_QUERY_MIN_CHARS,
    MEMORY_QUERY_RECENT_MESSAGES,
    MEMORY_RETRIEVAL_DIRECT_LIMIT,
    MEMORY_RETRIEVAL_RERANK_ENABLED,
    MEMORY_RETRIEVAL_THRESHOLD,
    MEMORY_RETRIEVAL_TIMEOUT_SECONDS,
    MEMORY_SEARCH_LIMIT,
    MODEL,
    MULTI_MESSAGE_CHARS_PER_SEC,
    MULTI_MESSAGE_DELAY_MAX,
    MULTI_MESSAGE_DELAY_MIN,
    MULTI_MESSAGE_DELAY_TOTAL_CAP,
    MULTI_MESSAGE_MAX,
    MULTI_MESSAGE_MAX_CHARS,
    MULTI_MESSAGE_MAX_TOTAL_CHARS,
    OPENROUTER_PROVIDER,
    PRICE_COMPLETION,
    PRICE_PROMPT_CACHE_HIT,
    PRICE_PROMPT_CACHE_MISS,
    PRICE_PROMPT_CACHE_WRITE,
    STREAM_PREVIEW_MIN_CHARS,
    STREAM_UPDATE_INTERVAL_SECONDS,
    STREAMING_ENABLED,
    VISION_MODE,
    apply_chat_gateway,
    chat_api_headers,
)
from berangaria.core import alerts, http_pool, state
from berangaria.core.decisions import DecisionError
from berangaria.core.state import (
    api_call_count,
    chat_tokens,
    get_history_lock,
    histories,
    save_history,
)
from berangaria.core.utils import now_local
from berangaria.memory import store as memory_store
from berangaria.prompts import SYSTEM_PROMPT, VISION_PROMPT_SUFFIX
from berangaria.tools.dispatch import (
    ToolTurn,
    available_tools_for_turn,
    dispatch_tool_call,
)
from berangaria.tools.schemas import TOOLS

logger = logging.getLogger(__name__)

_CHAT_HTTP_TIMEOUT = httpx.Timeout(
    connect=10.0,
    read=600.0,
    write=30.0,
    pool=10.0,
)


class _TimeoutScopedClient:
    """Delegate requests to a shared pooled AsyncClient with per-request timeout.

    Keeps the pooled client open across turns without mutating its shared
    default timeout, while passing per-request ``timeout`` through
    ``completion_transport`` (``post``) and ``streaming`` (``stream``).
    """

    def __init__(self, client: httpx.AsyncClient, timeout: httpx.Timeout) -> None:
        self._client = client
        self._timeout = timeout

    async def post(self, *args, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return await self._client.post(*args, **kwargs)

    def stream(self, *args, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return self._client.stream(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


@asynccontextmanager
async def _chat_http_client():
    """Return a pooled ``chat`` AsyncClient, or legacy per-turn client when patched."""
    if http_pool.is_async_client_patched(httpx):
        async with httpx.AsyncClient(timeout=600.0) as client:
            yield client
    else:
        yield _TimeoutScopedClient(
            http_pool.get_async_client("chat"),
            _CHAT_HTTP_TIMEOUT,
        )


def _normalize_provider_pin(value: object) -> str:
    """Normalize OpenRouter provider slug/display name (stripping optional /tier)."""
    base = str(value or "").strip().lower().split("/", 1)[0]
    return base.replace("-", "").replace("_", "").replace(" ", "")


def _provider_matches_pin(provider_name: str, pinned_only: list[object]) -> bool:
    raw_lower = provider_name.strip().lower()
    norm_actual = _normalize_provider_pin(provider_name)
    for item in pinned_only:
        item_lower = str(item or "").strip().lower()
        if raw_lower == item_lower:
            return True
        norm_item = _normalize_provider_pin(item)
        if norm_actual and norm_actual == norm_item:
            return True
    return False


def _provider_error_summary(response):
    """Extract stable OpenRouter error fields from HTTP or in-band responses."""
    try:
        data = response.json()
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    error = data.get("error")
    if not isinstance(error, dict):
        error = {}
    metadata = error.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    headers = getattr(response, "headers", {}) or {}
    generation_id = data.get("id") or headers.get("x-generation-id") or "unknown"
    return {
        "generation_id": _safe_error_value(generation_id, max_chars=96),
        "error_type": _safe_error_value(metadata.get("error_type"), max_chars=64),
        "provider_code": _safe_error_value(metadata.get("provider_code"), max_chars=64),
        "message": _safe_error_value(error.get("message")),
    }


def _rate_limit_retry_delay(response, failure_number):
    """Honor Retry-After, otherwise use bounded exponential backoff with jitter."""
    headers = getattr(response, "headers", {}) or {}
    raw_retry_after = headers.get("Retry-After")
    if raw_retry_after is None:
        raw_retry_after = headers.get("retry-after")
    if raw_retry_after not in (None, ""):
        try:
            return min(60.0, max(1.0, float(raw_retry_after))), "retry-after"
        except (TypeError, ValueError):
            pass
    base_delay = min(30.0, 5.0 * (2 ** max(0, failure_number - 1)))
    return min(30.0, max(1.0, base_delay * random.uniform(0.9, 1.1))), "backoff"


def _estimate_request_cost(
    usage: dict,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    cache_write_tokens: int,
) -> float:
    """Prefer the provider's billed `usage.cost`; otherwise estimate from prices."""
    billed = usage.get("cost")
    if billed is not None:
        try:
            return float(billed)
        except (TypeError, ValueError):
            pass

    cached = max(0, int(cached_tokens or 0))
    written = max(0, int(cache_write_tokens or 0))
    uncached = max(0, int(prompt_tokens or 0) - cached - written)
    return (
        (uncached / 1_000_000) * PRICE_PROMPT_CACHE_MISS
        + (cached / 1_000_000) * PRICE_PROMPT_CACHE_HIT
        + (written / 1_000_000) * PRICE_PROMPT_CACHE_WRITE
        + (int(completion_tokens or 0) / 1_000_000) * PRICE_COMPLETION
    )


ReplyDeliveryError = reply_delivery.ReplyDeliveryError


_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MONTHS = ["January", "February", "March", "April", "May", "June",
           "July", "August", "September", "October", "November", "December"]


def _current_date_str() -> str:
    """Calendar date only. Clock time already sits on each history message as [Time: HH:MM]."""
    now = now_local()
    return (
        f"Today is {_DAYS[now.weekday()]}, {now.day} "
        f"{_MONTHS[now.month - 1]} {now.year}."
    )


def _chat_session_id(history_key: str) -> str:
    """Stable opaque conversation id for one persisted chat scope."""
    digest = hashlib.sha256(str(history_key).encode("utf-8")).hexdigest()
    return f"berangaria-{digest}"


def _build_system_prompt() -> str:
    """Stable system prefix: personality, rules, optional vision suffix. No date."""
    system_prompt = SYSTEM_PROMPT
    if VISION_MODE:
        system_prompt += VISION_PROMPT_SUFFIX
    return system_prompt


def _build_payload_prefix() -> list[dict]:
    """Cached system prompt, then a daily date line that must not sit inside it."""
    return [
        {"role": "system", "content": _build_system_prompt()},
        {"role": "system", "content": _current_date_str()},
    ]


def _strip_unanswered_tool_calls(
    message: dict,
    *,
    finish_reason: str = "",
    key: str = "",
) -> dict:
    """Return a copy of a non-executed final assistant message without tool_calls."""
    copied = copy.deepcopy(message)
    if not copied.get("role"):
        copied["role"] = "assistant"
    had_tool_calls = "tool_calls" in copied
    raw_calls = copied.pop("tool_calls", None)
    if raw_calls:
        logger.warning(
            "⚠️ [yellow]Игнорирую невыполненные tool_calls при finish_reason=%r[/] (ключ=%s)",
            finish_reason,
            key,
        )
    if had_tool_calls and copied.get("content") is None:
        copied["content"] = ""
    return copied


def _sanitize_provider_trace(trace: list[dict]) -> list[dict]:
    """Guarantee no assistant tool_call is persisted without a matching tool result."""
    sanitized: list[dict] = []
    idx = 0
    while idx < len(trace):
        msg = trace[idx]
        role = msg.get("role")
        if role == "tool":
            # Drop orphan tool messages not paired with a preceding assistant tool_calls.
            idx += 1
            continue
        if role == "assistant" and "tool_calls" in msg:
            raw_calls = msg.get("tool_calls")
            idx += 1
            tool_block: list[dict] = []
            while idx < len(trace) and trace[idx].get("role") == "tool":
                tool_block.append(trace[idx])
                idx += 1

            answered_ids = {
                item.get("tool_call_id")
                for item in tool_block
                if isinstance(item.get("tool_call_id"), str)
                and item.get("tool_call_id")
            }
            valid_calls = [
                call
                for call in (raw_calls if isinstance(raw_calls, list) else [])
                if isinstance(call, dict)
                and isinstance(call.get("id"), str)
                and call["id"]
                and call["id"] in answered_ids
            ]
            if valid_calls:
                valid_ids = {call["id"] for call in valid_calls}
                if not isinstance(raw_calls, list) or len(valid_calls) != len(raw_calls):
                    msg = copy.deepcopy(msg)
                    msg["tool_calls"] = valid_calls
                sanitized.append(msg)
                emitted_tool_ids: set[str] = set()
                for tool_msg in tool_block:
                    tool_id = tool_msg.get("tool_call_id")
                    if tool_id in valid_ids and tool_id not in emitted_tool_ids:
                        sanitized.append(tool_msg)
                        emitted_tool_ids.add(tool_id)
            else:
                cleaned_msg = {
                    field: value
                    for field, value in msg.items()
                    if field != "tool_calls"
                }
                if cleaned_msg.get("content") is None:
                    cleaned_msg["content"] = ""
                sanitized.append(cleaned_msg)
            continue
        sanitized.append(msg)
        idx += 1
    return sanitized


def _provider_trace_for_history(
    payload_messages: list[dict],
    start: int,
    *,
    final_message: dict | None = None,
    terminal_tool_result: str | None = None,
    terminal_tool_call_id: str | None = None,
) -> list[dict]:
    """Copy the exact assistant/tool suffix needed for the next cache prefix.

    Normal final assistant messages have not been appended to ``payload_messages``
    yet, so callers pass them separately. Terminal Telegram tools do not make a
    follow-up model request; synthesize their tool results only after delivery is
    confirmed so the persisted transcript remains API-valid without claiming an
    action that the user never received.
    """
    trace = [
        copy.deepcopy(message)
        for message in payload_messages[max(0, start):]
        if isinstance(message, dict)
    ]
    if isinstance(final_message, dict):
        copied_final = copy.deepcopy(final_message)
        if not copied_final.get("role"):
            copied_final["role"] = "assistant"
        if terminal_tool_result is None and "tool_calls" in copied_final:
            copied_final.pop("tool_calls", None)
            if copied_final.get("content") is None:
                copied_final["content"] = ""
        trace.append(copied_final)

    if terminal_tool_result is not None:
        answered_ids = {
            message.get("tool_call_id")
            for message in trace
            if message.get("role") == "tool" and message.get("tool_call_id")
        }
        expanded: list[dict] = []
        idx = 0
        while idx < len(trace):
            msg = trace[idx]
            expanded.append(msg)
            idx += 1
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                while idx < len(trace) and trace[idx].get("role") == "tool":
                    expanded.append(trace[idx])
                    idx += 1
                for tool_call in msg.get("tool_calls") or []:
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = tool_call.get("id")
                    if (
                        isinstance(call_id, str)
                        and call_id
                        and call_id not in answered_ids
                        and (
                            terminal_tool_call_id is None
                            or call_id == terminal_tool_call_id
                        )
                    ):
                        expanded.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": terminal_tool_result,
                        })
                        answered_ids.add(call_id)
        trace = expanded

    return _sanitize_provider_trace(trace)


async def _safe_send_error_reply(
    update: Update,
    text: str,
    *,
    mentioned: bool,
) -> None:
    """Send a best-effort user-facing error notice without raising into retry loops."""
    if not mentioned:
        return
    message = getattr(update, "message", None)
    if message is None:
        return
    try:
        await message.reply_text(text)
    except Exception as exc:
        logger.warning(
            "⚠️ [yellow]Не удалось отправить сообщение об ошибке в Telegram:[/] %s",
            exc,
        )


def _multi_message_delay_seconds(
    text: str,
    *,
    prev_text: str | None = None,
    slept_total: float = 0.0,
) -> float:
    """Пауза перед следующим bubble: учитывает чтение предыдущего + длину следующего + jitter."""
    remaining = MULTI_MESSAGE_DELAY_TOTAL_CAP - slept_total
    if remaining <= 0:
        return 0.0
    next_base = len(text or "") / MULTI_MESSAGE_CHARS_PER_SEC
    if prev_text is not None:
        prev_len = len(prev_text)
        # Чем длиннее прошлый бабл, тем дольше его читают; короткий прошлый бабл
        # ограничивает ожидание сверху, чтобы пользователь не зависал в тишине.
        prev_base = prev_len / 55.0
        prev_cap = max(MULTI_MESSAGE_DELAY_MIN, 0.9 + prev_len / 75.0)
        base = min(0.55 * prev_base + 0.45 * next_base, prev_cap)
    else:
        base = next_base
    delay = max(MULTI_MESSAGE_DELAY_MIN, min(MULTI_MESSAGE_DELAY_MAX, base))
    delay *= random.uniform(0.82, 1.18)
    return max(0.0, min(delay, remaining))


def _build_memory_search_query(history: list, user_name: str) -> str:
    return memory_context.build_search_query(
        history,
        user_name,
        min_chars=MEMORY_QUERY_MIN_CHARS,
        recent_messages=MEMORY_QUERY_RECENT_MESSAGES,
        extract_plain_text=_extract_plain_text,
    )


def _build_memory_relevance_query(history: list, user_name: str) -> str:
    return memory_context.build_relevance_query(
        history,
        user_name,
        min_chars=MEMORY_QUERY_MIN_CHARS,
        extract_plain_text=_extract_plain_text,
    )


_is_general_memory_recall = memory_context.is_general_recall


def _approved_memory_recall_results(scope: str) -> dict:
    return memory_context.approved_recall_results(
        scope, search_limit=MEMORY_SEARCH_LIMIT
    )


def _format_memory_block(mem_results: dict, query: str = "") -> str:
    return memory_context.format_memory_block(
        mem_results,
        query,
        min_score=MEMORY_MIN_SCORE,
        max_chars=MEMORY_MAX_CHARS,
        search_limit=MEMORY_SEARCH_LIMIT,
    )


_count_memory_block_facts = memory_context.count_memory_block_facts
_filter_approved_memory_results = memory_context.filter_approved_results


async def summarize_history(history: list, *, key: str | None = None) -> list:
    session_id = _chat_session_id(key) if key else None
    return await summarization.summarize_history(
        history, session_id=session_id, key=key
    )


async def _mark_history_sent_to_provider(history: list, *, key: str) -> None:
    """Persist the first provider-send boundary for newly created history rows."""
    async with get_history_lock(key):
        pending = [
            message for message in history if message.get("provider_sent") is False
        ]
        if not pending:
            return
        native_enabled = bool(VISION_MODE and IMAGE_VISION_PROVIDER == "chat")
        previous_native_flags: list[tuple[dict, bool, bool]] = []
        for message in pending:
            message["provider_sent"] = True
            refs = message.get("media_images")
            if isinstance(refs, list) and refs:
                had_flag = "provider_native_images" in message
                prev_flag = bool(message.get("provider_native_images"))
                previous_native_flags.append((message, had_flag, prev_flag))
                resolved = native_enabled and any(
                    isinstance(ref, dict)
                    and isinstance(ref.get("id"), str)
                    and state.get_cached_media_image(ref["id"]) is not None
                    for ref in refs
                )
                message["provider_native_images"] = bool(resolved)
        histories[key] = history
        if not save_history(key):
            for message in pending:
                message["provider_sent"] = False
            for message, had_flag, prev_flag in previous_native_flags:
                if had_flag:
                    message["provider_native_images"] = prev_flag
                else:
                    message.pop("provider_native_images", None)
            raise RuntimeError(
                "не удалось сохранить границу отправки истории провайдеру"
            )


async def send_llm_request(
    update: Update, context: ContextTypes.DEFAULT_TYPE, key: str,
    history: list, user_name: str, user_id: int, mentioned: bool = False,
) -> TurnOutcome:
    """Run one selected model turn while keeping Telegram presence current."""
    message = update.message
    chat = getattr(message, "chat", None) or update.effective_chat
    thread_id = effective_message_thread_id(message)
    async with ChatActionHeartbeat(
        chat,
        action="typing",
        message_thread_id=thread_id,
    ) as chat_actions:
        return await _run_llm_turn(
            update,
            context,
            key,
            history,
            user_name,
            user_id,
            mentioned,
            chat_actions=chat_actions,
        )


def _is_transient_memory_search_error(exc: BaseException) -> bool:
    """True for stale TLS/socket errors on Gemini embedding calls inside Mem0."""
    if isinstance(exc, (ssl.SSLError, OSError, httpx.TransportError)):
        return True
    msg = str(exc)
    return any(
        marker in msg
        for marker in (
            "UNEXPECTED_EOF_WHILE_READING",
            "SSLEOFError",
            "ConnectError",
            "ConnectionReset",
            "Server disconnected",
        )
    )


def _list_approved_facts_safe(scope: str) -> list[state.MemoryFactRecord]:
    try:
        return state.list_memory_facts(scope)
    except sqlite3.OperationalError:
        return []


async def _search_mem0_with_retry(
    query: str, *, key: str, limit: int | None = None
) -> dict:
    """Run Mem0 vector search with one fast retry on transient TLS/socket drops."""
    effective_limit = MEMORY_SEARCH_LIMIT if limit is None else max(1, int(limit))
    for attempt in (1, 2):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    memory_store.memory.search,
                    query,
                    filters={"user_id": key},
                    limit=effective_limit,
                ),
                timeout=15.0,
            )
        except TimeoutError:
            raise
        except Exception as exc:
            if attempt == 1 and _is_transient_memory_search_error(exc):
                logger.warning(
                    "⚠️ [yellow]Память: транзиентный сетевой сбой поиска (%s), повтор...[/]",
                    exc,
                )
                await asyncio.sleep(0.25)
                continue
            raise
    return {"results": []}


async def _run_llm_turn(
    update: Update, context: ContextTypes.DEFAULT_TYPE, key: str,
    history: list, user_name: str, user_id: int, mentioned: bool = False,
    *, chat_actions: ChatActionHeartbeat,
) -> TurnOutcome:

    # Автосуммаризация при достижении 85% от лимита токенов
    context_threshold = int(MAX_CONTEXT_TOKENS * 0.85)
    if (chat_tokens.get(key) or 0) > context_threshold:
        logger.info(f"📝 [yellow]Автосуммаризация[/] для key={key}")
        history = await summarize_history(history, key=key)
        async with get_history_lock(key):
            histories[key] = history
            save_history(key)

    # Reply handles [#N] only in the payload copy; persisted history stays clean.
    # Date is a second system message so the long personality prefix can cache.
    payload_messages = _build_payload_prefix() + _render_history_for_api(
        history,
        native_images=bool(VISION_MODE and IMAGE_VISION_PROVIDER == "chat"),
    )
    sid_to_mid = _build_sid_map(history)

    try:
        # Валидация ключа для безопасности
        if not state.is_valid_memory_scope(key):
            logger.warning(f"⚠️ [yellow]Невалидный ключ памяти:[/] {key}")
        else:
            all_approved = _list_approved_facts_safe(key)
            query = _build_memory_search_query(history, user_name) if all_approved else ""
            if not all_approved:
                if FULL_DEBUG_LOGS:
                    logger.debug(f"🔍 Поиск памяти пропущен: в SQLite нет фактов (scope={key})")
            elif not query:
                if FULL_DEBUG_LOGS:
                    logger.debug(f"🔍 Mem0 поиск пропущен: нет содержательного query (scope={key})")
            else:
                relevance_query = _build_memory_relevance_query(history, user_name)
                if _is_general_memory_recall(relevance_query):
                    approved_results = _approved_memory_recall_results(key)
                    results_count = len(approved_results["results"])
                    if FULL_DEBUG_LOGS:
                        logger.debug(f"🔍 Память: общий recall из SQLite (scope={key})")
                    mem_text = _format_memory_block(
                        approved_results,
                        query=relevance_query,
                    )
                elif MEMORY_RETRIEVAL_RERANK_ENABLED:
                    dialogue_snippet = memory_context.build_dialogue_snippet(
                        history,
                        max_messages=4,
                        max_chars=1200,
                        extract_plain_text=_extract_plain_text,
                    )
                    approved_results = None
                    if len(all_approved) <= MEMORY_RETRIEVAL_DIRECT_LIMIT:
                        candidate_facts = [item.fact for item in all_approved]
                        results_count = len(candidate_facts)
                    elif memory_store.memory:
                        if FULL_DEBUG_LOGS:
                            logger.debug(f"🔍 Mem0 поиск (rerank): query='{query[:80]}', scope={key}")
                        wide_limit = max(MEMORY_SEARCH_LIMIT * 2, 16)
                        mem_results = await _search_mem0_with_retry(
                            query, key=key, limit=wide_limit
                        )
                        results_count = len(mem_results.get("results", []))
                        approved_results = _filter_approved_memory_results(mem_results, key)
                        soft_floor = min(MEMORY_MIN_SCORE, 0.25)
                        candidate_facts = [
                            item["memory"]
                            for item in approved_results.get("results", [])
                            if (item.get("score") or 0.0) >= soft_floor and item.get("memory")
                        ]
                    else:
                        candidate_facts = [
                            item.fact for item in all_approved[-MEMORY_RETRIEVAL_DIRECT_LIMIT:]
                        ]
                        results_count = len(candidate_facts)

                    if candidate_facts and dialogue_snippet:
                        try:
                            mem_text = await memory_context.rerank_facts_with_decisions(
                                dialogue_snippet=dialogue_snippet,
                                user_name=user_name,
                                facts=candidate_facts,
                                threshold=MEMORY_RETRIEVAL_THRESHOLD,
                                max_chars=MEMORY_MAX_CHARS,
                                search_limit=MEMORY_SEARCH_LIMIT,
                                timeout=MEMORY_RETRIEVAL_TIMEOUT_SECONDS,
                            )
                        except (DecisionError, TimeoutError) as exc:
                            logger.warning(
                                "⚠️ [yellow]Память: retrieval rerank не удался (%s), "
                                "фоллбэк в локальный фильтр[/] scope=%s",
                                exc,
                                key,
                            )
                            if approved_results is None:
                                if memory_store.memory:
                                    mem_results = await _search_mem0_with_retry(query, key=key)
                                    results_count = len(mem_results.get("results", []))
                                    approved_results = _filter_approved_memory_results(
                                        mem_results, key
                                    )
                                else:
                                    approved_results = {"results": []}
                            mem_text = _format_memory_block(
                                approved_results,
                                query=relevance_query,
                            )
                    else:
                        mem_text = ""
                else:
                    if memory_store.memory:
                        if FULL_DEBUG_LOGS:
                            logger.debug(f"🔍 Mem0 поиск: query='{query[:80]}', scope={key}")

                        mem_results = await _search_mem0_with_retry(query, key=key)

                        results_count = len(mem_results.get('results', []))
                        approved_results = _filter_approved_memory_results(mem_results, key)
                    else:
                        approved_results = {"results": []}
                        results_count = 0
                        if FULL_DEBUG_LOGS:
                            logger.debug(f"🔍 Mem0 поиск пропущен: хранилище недоступно (scope={key})")

                    mem_text = _format_memory_block(
                        approved_results,
                        query=relevance_query,
                    )

                if mem_text and payload_messages[-1]["role"] == "user":
                    mem_suffix = f"\n\n[Context from memory:\n{mem_text}\n]"
                    last_content = payload_messages[-1]["content"]
                    if isinstance(last_content, list):
                        updated_parts = copy.deepcopy(last_content)
                        attached = False
                        for part in updated_parts:
                            if isinstance(part, dict) and part.get("type") == "text":
                                part["text"] = f"{part.get('text', '')}{mem_suffix}"
                                attached = True
                                break
                        if not attached:
                            updated_parts.insert(
                                0, {"type": "text", "text": mem_suffix.lstrip()}
                            )
                        payload_messages[-1] = {
                            "role": "user",
                            "content": updated_parts,
                        }
                    else:
                        payload_messages[-1] = {
                            "role": "user",
                            "content": f"{last_content}{mem_suffix}",
                        }
                    facts_count = _count_memory_block_facts(mem_text)

                    # Краткий лог для INFO, детальный для DEBUG
                    logger.info(f"🧠 Память: найдено {results_count} → загружено {facts_count} фактов ({len(mem_text)} символов)")

                    if FULL_DEBUG_LOGS:
                        logger.debug(f"📝 Факты:\n{mem_text}")

    except TimeoutError:
        logger.warning(f"⚠️ [yellow]Память: таймаут поиска (15s), продолжаем без неё[/] scope={key}")
    except Exception as e:
        logger.error(f"⚠️ [red]Ошибка получения памяти:[/] {e}")

    # Мутируемое состояние хода (статусная плашка, реакции, стикеры, pending_reply) —
    # см. tool_handlers.ToolTurn. Живёт весь retry-цикл.
    is_group = getattr(getattr(update, "effective_chat", None), "type", None) in (
        "group",
        "supergroup",
    )
    turn = ToolTurn(
        chat_actions=chat_actions,
        mentioned=mentioned,
        is_group=is_group,
    )

    async def _request_completion(client, payload, headers):
        stream_fn = stream_chat_completion

        async def _stream_with_turn(*args, on_content=None, **kwargs):
            preview = getattr(on_content, "__self__", None)
            if (
                preview is not None
                and hasattr(preview, "turn")
                and preview.turn is None
            ):
                preview.turn = turn
            return await stream_fn(*args, on_content=on_content, **kwargs)

        runtime = completion_transport.CompletionRuntime(
            update=update,
            context=context,
            api_url=CHAT_API_URL,
            streaming_enabled=STREAMING_ENABLED,
            update_interval_seconds=STREAM_UPDATE_INTERVAL_SECONDS,
            preview_min_chars=STREAM_PREVIEW_MIN_CHARS,
            stream_chat_completion=_stream_with_turn,
        )
        return await completion_transport.request_completion(
            client, payload, headers, turn, runtime
        )

    async def _delete_turn_status():
        await reply_delivery.delete_turn_status(turn)

    async def _stop_chat_actions():
        if chat_actions is not None:
            await chat_actions.stop()

    def _delivery_runtime() -> reply_delivery.DeliveryRuntime:
        return reply_delivery.DeliveryRuntime(
            update=update,
            context=context,
            clean_reply=_clean_reply,
            is_parse_error=_is_parse_error,
            multi_message_delay_seconds=_multi_message_delay_seconds,
        )

    async def _deliver(
        text: str,
        target_mid,
        status_msg,
        *,
        quote: str | None = None,
        quote_position: int | None = None,
    ):
        sent_mid = await reply_delivery.deliver(
            text,
            target_mid,
            status_msg,
            _delivery_runtime(),
            quote=quote,
            quote_position=quote_position,
        )
        if status_msg is not None and turn.status_message is status_msg:
            turn.status_message = None
            turn.status_text = None
        return sent_mid

    async def _deliver_multi(messages: list[str], target_mid, status_msg):
        target_sid = (
            next((sid for sid, mid in sid_to_mid.items() if mid == target_mid), None)
            if target_mid is not None
            else None
        )
        receipts = await reply_delivery.deliver_multi(
            messages,
            target_mid,
            status_msg,
            _delivery_runtime(),
            target_sid=target_sid,
        )
        if status_msg is not None and turn.status_message is status_msg:
            turn.status_message = None
            turn.status_text = None
        return receipts

    async def _save_assistant(
        text: str,
        *,
        provider_message: dict | None = None,
        provider_messages: list[dict] | None = None,
        delivered_messages: list[DeliveredMessage] | None = None,
        sent_mid: int | None = None,
    ):
        return await assistant_turn.save_assistant_turn(
            text,
            turn=turn,
            key=key,
            history=history,
            provider_message=provider_message,
            provider_messages=provider_messages,
            delivered_messages=delivered_messages,
            sent_mid=sent_mid,
        )

    def _target_identity(target_mid: int | None) -> tuple[int | None, str | None]:
        if target_mid is not None:
            target = next(
                (
                    item
                    for item in history
                    if item.get("role") == "user" and item.get("mid") == target_mid
                ),
                None,
            )
            if target is not None and target.get("author_id") is not None:
                try:
                    return int(target["author_id"]), target.get("author_name")
                except (TypeError, ValueError):
                    pass
            if target_mid != getattr(update.message, "message_id", None):
                return None, None
        return user_id, user_name

    def _record_reply(
        sent_mid: int | None,
        *,
        target_mid: int | None,
        mode: str,
        bubbles: int = 1,
    ) -> None:
        target_id, target_name = _target_identity(target_mid)
        analytics_store.record_event(
            "assistant_reply",
            chat_id=update.effective_chat.id,
            chat_type=update.effective_chat.type,
            actor_kind="bot",
            target_user_id=target_id,
            target_user_name=target_name,
            message_id=sent_mid,
            details={"mode": mode, "bubbles": max(1, bubbles)},
        )

    async def _alert(category: str, message: str, error: BaseException | None = None) -> None:
        try:
            await alerts.notify_owner(
                context.bot,
                category=category,
                message=f"chat={update.effective_chat.id}: {message}",
                error=error,
            )
        except Exception as exc:
            logger.warning("⚠️ [yellow]Не удалось отправить алерт владельцу:[/] %s", exc)

    # Everything appended after this boundary is the provider-only side of the
    # current turn (assistant tool calls, tool results, final raw assistant). It is
    # persisted beside the Telegram-visible text after confirmed delivery.
    provider_turn_start = len(payload_messages)

    # From this point on the exact rendered history may reach the provider. Mark
    # explicit new rows before network I/O so an ambiguous timeout cannot make a
    # possibly cached prefix mutable again.
    await _mark_history_sent_to_provider(history, key=key)

    async with _chat_http_client() as client:
        if FULL_DEBUG_LOGS:
            llm_diagnostics.log_request(payload_messages, enabled=True)

        api_failures = 0
        tool_rounds = 0
        # Keep tool schemas static across all rounds of a turn to preserve KV prefix cache.
        turn_tools = available_tools_for_turn(turn, TOOLS)
        while True:
            gen_params = dict(GENERATION_PARAMS)

            session_id = _chat_session_id(key)
            request_body = {
                "model": MODEL,
                "messages": payload_messages,
                "max_tokens": MAX_REPLY_TOKENS,
                "tools": turn_tools,
                **gen_params,
            }
            payload = apply_chat_gateway(
                request_body,
                session_id=session_id,
            )

            try:
                headers = chat_api_headers(session_id=session_id)
                
                response = await _request_completion(client, payload, headers)

                if response.status_code == 400:
                    await _delete_turn_status()
                    logger.error(f"[red]400:[/] {response.text}")
                    await _alert(
                        "LLM bad request",
                        "API вернул 400; история чата сохранена",
                    )
                    await _safe_send_error_reply(
                        update,
                        "⚠️ API отклонил запрос. История сохранена; попробуйте ещё раз.",
                        mentioned=mentioned,
                    )
                    return TurnOutcome.FAILED

                # Обработка rate limiting
                if response.status_code == 429:
                    api_failures += 1
                    error_summary = _provider_error_summary(response)
                    payload_chars = len(json.dumps(payload, ensure_ascii=False, default=str))
                    if api_failures >= MAX_API_RETRIES:
                        logger.error(
                            "Rate limit (429) exhausted: generation=%s type=%s provider_code=%s "
                            "message=%r; tool_rounds=%s web_search=%s read_url=%s "
                            "messages=%s payload_chars=%s",
                            error_summary["generation_id"],
                            error_summary["error_type"],
                            error_summary["provider_code"],
                            error_summary["message"],
                            tool_rounds,
                            turn.web_search_calls,
                            turn.read_url_calls,
                            len(payload_messages),
                            payload_chars,
                        )
                        await _delete_turn_status()
                        await _alert(
                            "LLM rate limit",
                            "исчерпаны повторы после HTTP 429; "
                            f"generation={error_summary['generation_id']} "
                            f"type={error_summary['error_type']} "
                            f"provider_code={error_summary['provider_code']}",
                        )
                        await _safe_send_error_reply(
                            update,
                            "❌ API временно перегружен. Попробуйте позже.",
                            mentioned=mentioned,
                        )
                        return TurnOutcome.FAILED
                    retry_after, delay_source = _rate_limit_retry_delay(response, api_failures)
                    logger.warning(
                        "⚠️ Rate limit (429): generation=%s type=%s provider_code=%s "
                        "message=%r; ждём %gs (%s) перед retry %s/%s; "
                        "tool_rounds=%s web_search=%s read_url=%s messages=%s payload_chars=%s",
                        error_summary["generation_id"],
                        error_summary["error_type"],
                        error_summary["provider_code"],
                        error_summary["message"],
                        retry_after,
                        delay_source,
                        api_failures,
                        MAX_API_RETRIES - 1,
                        tool_rounds,
                        turn.web_search_calls,
                        turn.read_url_calls,
                        len(payload_messages),
                        payload_chars,
                    )
                    await asyncio.sleep(retry_after)
                    continue

                if response.status_code != 200:
                    logger.error(f"❌ [red]API error {response.status_code}:[/] {response.text[:200]}")
                    api_failures += 1
                    if api_failures < MAX_API_RETRIES:
                        await asyncio.sleep(2 ** (api_failures - 1))
                        continue
                    await _delete_turn_status()
                    await _alert(
                        "LLM API error",
                        f"исчерпаны повторы после HTTP {response.status_code}",
                    )
                    await _safe_send_error_reply(
                        update,
                        f"❌ Ошибка API: {response.status_code}",
                        mentioned=mentioned,
                    )
                    return TurnOutcome.FAILED

                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("API response must be a JSON object")
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError("API response must contain nonempty choices")
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise ValueError("API response choice must be an object")
                message = choice.get("message")
                if not isinstance(message, dict):
                    raise ValueError("API response message must be an object")
                finish_reason = choice.get('finish_reason', '')
                if str(finish_reason or '').lower() == 'error':
                    raise RuntimeError("API завершил ответ с finish_reason='error'")
                # Only a validated provider round refreshes the retry budget;
                # malformed HTTP 200 responses must exhaust it like other failures.
                # Tool rounds retain their independent MAX_TOOL_ROUNDS ceiling.
                api_failures = 0
                raw_usage = data.get("usage")
                usage = raw_usage if isinstance(raw_usage, dict) else {}
                llm_diagnostics.log_router_metadata(data, response.headers)

                raw_provider = data.get("provider")
                provider_name = str(raw_provider or CHAT_PROVIDER)
                pinned_only = (
                    OPENROUTER_PROVIDER.get("only")
                    if CHAT_PROVIDER == "openrouter" and isinstance(OPENROUTER_PROVIDER, dict)
                    else None
                )
                if isinstance(pinned_only, list) and pinned_only:
                    if raw_provider is None:
                        logger.warning(
                            "OpenRouter не вернул provider; ожидался %s",
                            pinned_only,
                        )
                    elif not _provider_matches_pin(provider_name, pinned_only):
                        generation_id = str(data.get("id") or "unknown")
                        logger.error(
                            "OpenRouter нарушил pin провайдера: expected=%s actual=%s generation=%s",
                            pinned_only,
                            provider_name,
                            generation_id,
                        )
                        await _alert(
                            "LLM routing provider",
                            f"OpenRouter вернул provider={provider_name}, "
                            f"ожидался {pinned_only}; generation={generation_id}",
                        )

                if usage:
                    total_cost = llm_diagnostics.record_usage(
                        usage,
                        key=key,
                        chat_tokens=chat_tokens,
                        estimate_request_cost=_estimate_request_cost,
                    )
                    details = usage.get("prompt_tokens_details") or {}
                    model_name = str(data.get("model") or MODEL)
                    prompt_tokens = llm_diagnostics._nonneg_int(
                        usage.get("prompt_tokens")
                    )
                    completion_tokens = llm_diagnostics._nonneg_int(
                        usage.get("completion_tokens")
                    )
                    total_tokens = llm_diagnostics._nonneg_int(
                        usage.get("total_tokens")
                    )
                    cached_tokens = llm_diagnostics.cached_prompt_tokens(usage)
                    cache_write_tokens = (
                        llm_diagnostics._nonneg_int(details.get("cache_write_tokens"))
                        if isinstance(details, dict)
                        else 0
                    )
                    cache_ratio = (
                        (cached_tokens / prompt_tokens) * 100
                        if prompt_tokens
                        else 0.0
                    )
                    logger.info(
                        "🧭 Маршрут: provider=%s model=%s session=%s cache=%.1f%%",
                        provider_name,
                        model_name,
                        session_id[-12:],
                        cache_ratio,
                    )
                    analytics_store.record_llm_usage(
                        chat_id=update.effective_chat.id,
                        chat_type=update.effective_chat.type,
                        user_id=user_id,
                        user_name=user_name,
                        provider=provider_name,
                        model=model_name,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        cache_write_tokens=cache_write_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        cost_usd=total_cost,
                    )
                if (
                    finish_reason == 'tool_calls'
                    and isinstance(message.get('tool_calls'), list)
                    and message['tool_calls']
                ):
                    tool_rounds += 1
                    if tool_rounds > MAX_TOOL_ROUNDS:
                        logger.error(f"❌ Превышен лимит tool-call раундов ({MAX_TOOL_ROUNDS})")
                        await _delete_turn_status()
                        await _alert(
                            "LLM tool loop",
                            f"превышен лимит tool-call раундов ({MAX_TOOL_ROUNDS})",
                        )
                        await _safe_send_error_reply(
                            update,
                            "❌ Не удалось завершить обработку инструментов. Попробуйте переформулировать запрос.",
                            mentioned=mentioned,
                        )
                        return TurnOutcome.FAILED
                    payload_messages.append(message)
                    turn.pending_reply = None
                    turn.pending_messages = None  # list[OutgoingMessage] если send_messages
                    turn.terminal_tool_call_id = None

                    for tool_call in message['tool_calls']:
                        try:
                            await dispatch_tool_call(
                                turn, payload_messages, update, context,
                                tool_call, sid_to_mid, history,
                            )
                        except Exception as exc:
                            logger.exception(f"❌ Ошибка инструмента: {exc}")
                            payload_messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.get("id", ""),
                                "content": f"Инструмент завершился ошибкой: {exc}",
                            })

                    # reply_to_message терминальный и приоритетный: если модель его вызвала,
                    # отправляем выбранный ответ и завершаем — без ещё одного витка к API
                    # и без дефолтного реплая ниже (двойной отправки не будет).
                    if turn.pending_reply is not None:
                        (
                            reply_mid,
                            reply_text,
                            reply_sid,
                            reply_quote,
                            reply_quote_position,
                        ) = turn.pending_reply
                        try:
                            reply_text = _clean_reply(reply_text)
                        except Exception as exc:
                            # Ход терминальный: payload_messages уже содержит
                            # assistant-сообщение с tool_calls, на которые нет
                            # ответов. Уронить это в общий retry-обработчик значит
                            # переотправить такой payload, получить 400 и стереть
                            # историю чата. Завершаем ход здесь.
                            logger.exception(
                                f"❌ Не удалось подготовить текст реплая: {exc}"
                            )
                            await _delete_turn_status()
                            if turn.reactions_made or turn.stickers_made:
                                await _save_assistant(
                                    "",
                                    provider_messages=_provider_trace_for_history(
                                        payload_messages,
                                        provider_turn_start,
                                        terminal_tool_result=(
                                            "Текстовый ответ не был отправлен; "
                                            "ход завершён уже выполненным действием."
                                        ),
                                        terminal_tool_call_id=turn.terminal_tool_call_id,
                                    ),
                                )
                                return TurnOutcome.DELIVERED
                            return TurnOutcome.FAILED
                        api_call_count[key] = api_call_count.get(key, 0) + 1
                        if reply_text:
                            logger.info(f"↩️ [magenta]Ответ реплаем на[/] [#{reply_sid}]")
                            await _stop_chat_actions()
                            try:
                                sent_mid = await _deliver(
                                    reply_text,
                                    reply_mid,
                                    turn.status_message,
                                    quote=reply_quote,
                                    quote_position=reply_quote_position,
                                )
                            except Exception as exc:
                                logger.exception(f"❌ Не удалось доставить ответ: {exc}")
                                await _alert(
                                    "Telegram delivery",
                                    "не удалось доставить адресный ответ",
                                    exc,
                                )
                                if turn.reactions_made or turn.stickers_made:
                                    await _save_assistant(
                                        "",
                                        provider_messages=_provider_trace_for_history(
                                            payload_messages,
                                            provider_turn_start,
                                            terminal_tool_result=(
                                                "Telegram не подтвердил текстовый ответ; "
                                                "ход завершён уже выполненным действием."
                                            ),
                                            terminal_tool_call_id=turn.terminal_tool_call_id,
                                        ),
                                    )
                                raise ReplyDeliveryError(
                                    "Telegram не подтвердил доставку ответа"
                                ) from exc
                            await _save_assistant(
                                reply_text,
                                sent_mid=sent_mid,
                                provider_messages=_provider_trace_for_history(
                                    payload_messages,
                                    provider_turn_start,
                                    terminal_tool_result=(
                                        "Ответ доставлен в Telegram. Ход завершён."
                                    ),
                                    terminal_tool_call_id=turn.terminal_tool_call_id,
                                ),
                            )
                            _record_reply(
                                sent_mid,
                                target_mid=reply_mid,
                                mode="reply",
                            )
                        else:
                            # reply_to_message без текста — отправлять нечего (пустых сообщений не шлём)
                            if turn.reactions_made or turn.sticker_sent:
                                await _save_assistant(
                                    "",
                                    provider_messages=_provider_trace_for_history(
                                        payload_messages,
                                        provider_turn_start,
                                        terminal_tool_result=(
                                            "Текстовый ответ пуст; ход завершён "
                                            "уже выполненным действием."
                                        ),
                                        terminal_tool_call_id=turn.terminal_tool_call_id,
                                    ),
                                )
                                if turn.sticker_sent:
                                    _record_reply(
                                        None,
                                        target_mid=reply_mid,
                                        mode="sticker",
                                    )
                            elif not mentioned:
                                logger.info("🤫 [dim]Промолчала (ambient, reply без текста)[/]")
                            else:
                                logger.warning("⚠️ [yellow]reply_to_message без текста при прямом обращении[/]")
                            await _delete_turn_status()
                        if reply_text or turn.reactions_made or turn.sticker_sent:
                            return TurnOutcome.DELIVERED
                        return TurnOutcome.FAILED if mentioned else TurnOutcome.SILENT

                    # send_messages — terminal burst with per-bubble reply targets.
                    if turn.pending_messages:
                        messages = list(turn.pending_messages)
                        turn.pending_messages = None
                        api_call_count[key] = api_call_count.get(key, 0) + 1
                        target_mid = update.message.message_id if mentioned else None
                        logger.info(
                            f"💬 [magenta]Серия из {len(messages)} сообщений[/]"
                        )
                        await _stop_chat_actions()
                        is_addressed = isinstance(messages[0], OutgoingMessage)
                        receipts: list[DeliveredMessage] = []
                        try:
                            if is_addressed:
                                outgoing = []
                                for item in messages:
                                    cleaned = _clean_reply(item.text)
                                    if cleaned:
                                        outgoing.append(
                                            OutgoingMessage(
                                                cleaned,
                                                item.reply_mid,
                                                item.reply_sid,
                                                quote=item.quote,
                                                quote_position=item.quote_position,
                                            )
                                        )
                                if outgoing:
                                    status_msg = turn.status_message
                                    receipts = await reply_delivery.deliver_addressed(
                                        outgoing,
                                        status_msg,
                                        _delivery_runtime(),
                                    )
                                    if status_msg is not None and turn.status_message is status_msg:
                                        turn.status_message = None
                                        turn.status_text = None
                                else:
                                    await _delete_turn_status()
                                    receipts = []
                            else:
                                receipts = await _deliver_multi(
                                    messages, target_mid, turn.status_message
                                )
                            delivered = [item.text for item in receipts]
                            sent_mid = receipts[0].message_id if receipts else None
                        except Exception as exc:
                            logger.exception(
                                f"❌ Не удалось доставить серию сообщений: {exc}"
                            )
                            await _alert(
                                "Telegram delivery",
                                "не удалось доставить серию сообщений",
                                exc,
                            )
                            if turn.reactions_made or turn.stickers_made:
                                await _save_assistant(
                                    "",
                                    provider_messages=_provider_trace_for_history(
                                        payload_messages,
                                        provider_turn_start,
                                        terminal_tool_result=(
                                            "Telegram не подтвердил пакет сообщений; "
                                            "ход завершён уже выполненным действием."
                                        ),
                                        terminal_tool_call_id=turn.terminal_tool_call_id,
                                    ),
                                )
                            raise ReplyDeliveryError(
                                "Telegram не подтвердил доставку серии сообщений"
                            ) from exc
                        if delivered:
                            # One history row: joined bubbles (prefix cache / summarizer).
                            history_text = "\n".join(delivered)
                            await _save_assistant(
                                history_text,
                                delivered_messages=receipts,
                                sent_mid=sent_mid,
                                provider_messages=_provider_trace_for_history(
                                    payload_messages,
                                    provider_turn_start,
                                    terminal_tool_result=(
                                        f"Telegram подтвердил первые {len(delivered)} "
                                        f"из {len(messages)} сообщений по порядку. "
                                        f"Не подтверждено: {len(messages) - len(delivered)}. "
                                        "Не повторяй пакет: неподтверждённая отправка "
                                        "могла дойти. Ход завершён."
                                    ),
                                    terminal_tool_call_id=turn.terminal_tool_call_id,
                                ),
                            )
                            if is_addressed:
                                addressed_targets = [
                                    receipt for receipt in receipts
                                    if receipt.reply_mid is not None
                                ]
                                _record_reply(
                                    receipts[0].message_id,
                                    target_mid=(
                                        addressed_targets[0].reply_mid
                                        if addressed_targets
                                        else None
                                    ),
                                    mode="addressed",
                                    bubbles=len(receipts),
                                )
                            else:
                                _record_reply(
                                    sent_mid,
                                    target_mid=target_mid,
                                    mode="multi",
                                    bubbles=len(delivered),
                                )
                        elif turn.reactions_made or turn.stickers_made:
                            await _save_assistant(
                                "",
                                provider_messages=_provider_trace_for_history(
                                    payload_messages,
                                    provider_turn_start,
                                    terminal_tool_result=(
                                        "Текстовые сообщения не отправлены; ход завершён "
                                        "уже выполненным действием."
                                    ),
                                    terminal_tool_call_id=turn.terminal_tool_call_id,
                                ),
                            )
                        if delivered or turn.reactions_made or turn.stickers_made:
                            return TurnOutcome.DELIVERED
                        return TurnOutcome.FAILED if mentioned else TurnOutcome.SILENT

                    # Стикер уже в чате — это полный ответ, лишний round-trip к API не нужен.
                    if turn.sticker_sent:
                        await _stop_chat_actions()
                        api_call_count[key] = api_call_count.get(key, 0) + 1
                        provider_tool_trace = _provider_trace_for_history(
                            payload_messages,
                            provider_turn_start,
                        )
                        await _save_assistant(
                            "",
                            provider_messages=provider_tool_trace,
                        )
                        _record_reply(
                            None,
                            target_mid=(
                                turn.sticker_target_mid
                                if turn.sticker_target_mid is not None
                                else update.message.message_id
                            ),
                            mode="sticker",
                        )
                        logger.info("🎨 [dim]Ход завершён стикером (без доп. текста)[/]")
                        await _delete_turn_status()
                        return TurnOutcome.DELIVERED

                    continue

                final_message = _strip_unanswered_tool_calls(
                    message,
                    finish_reason=str(finish_reason or ""),
                    key=key,
                )
                raw_reply = final_message.get('content')
                reply = raw_reply if isinstance(raw_reply, str) else ''
                provider_final_trace = _provider_trace_for_history(
                    payload_messages,
                    provider_turn_start,
                    final_message=final_message,
                )
                
                # В DEBUG показываем полный ответ модели
                if FULL_DEBUG_LOGS:
                    llm_diagnostics.log_response(
                        reply, finish_reason, enabled=True
                    )
                # Увеличиваем счётчик вызовов API
                api_call_count[key] = api_call_count.get(key, 0) + 1

                reply = _clean_reply(reply)

                if not reply:
                    if turn.reactions_made or turn.sticker_sent:
                        # Ограничилась реакцией/стикером — валидный ответ.
                        await _save_assistant(
                            "",
                            provider_message=final_message,
                            provider_messages=provider_final_trace,
                        )
                        if turn.sticker_sent:
                            _record_reply(
                                None,
                                target_mid=(
                                    turn.sticker_target_mid
                                    if turn.sticker_target_mid is not None
                                    else update.message.message_id
                                ),
                                mode="sticker",
                            )
                        await _delete_turn_status()
                        return TurnOutcome.DELIVERED
                    if not mentioned:
                        logger.info(f"🤫 [dim]Промолчала (ambient)[/] (ключ={key})")
                        await _delete_turn_status()
                        return TurnOutcome.SILENT
                    logger.warning(f"⚠️ [yellow]Пустой ответ при прямом обращении[/] (ключ={key})")
                    await _delete_turn_status()
                    return TurnOutcome.FAILED

                if finish_reason == 'length':
                    logger.warning(f"⚠️ [yellow]Ответ обрезан по лимиту токенов[/] (ключ={key})")
                    reply += "\n\n_(ответ обрезан)_"

                # Долговременная память обрабатывается отдельно из SQLite-очереди;
                # доставка ответа не зависит от extractor/verifier.

                # Модель не выбрала инструмент reply_to_message / send_messages:
                # адресное обращение → реплай на триггер (как раньше);
                # ambient (случайный пинг) → обычное сообщение без reply.
                target_mid = update.message.message_id if mentioned else None
                auto_bubbles = (
                    None
                    if finish_reason == 'length' or turn.web_tool_calls > 0
                    else _split_conversational_bubbles(
                        reply,
                        max_bubbles=MULTI_MESSAGE_MAX,
                        max_chars=MULTI_MESSAGE_MAX_CHARS,
                        max_total_chars=MULTI_MESSAGE_MAX_TOTAL_CHARS,
                    )
                )
                await _stop_chat_actions()
                try:
                    if auto_bubbles:
                        logger.info(
                            f"💬 [magenta]Авто-серия из {len(auto_bubbles)} баблов[/]"
                        )
                        delivered_receipts = await _deliver_multi(
                            auto_bubbles, target_mid, turn.status_message
                        )
                        sent_mid = (
                            delivered_receipts[0].message_id
                            if delivered_receipts
                            else None
                        )
                        delivered_bubbles = [item.text for item in delivered_receipts]
                    else:
                        sent_mid = await _deliver(reply, target_mid, turn.status_message)
                        delivered_receipts = None
                        delivered_bubbles = None
                except Exception as exc:
                    logger.exception(f"❌ Не удалось доставить ответ: {exc}")
                    await _alert(
                        "Telegram delivery",
                        "не удалось доставить ответ",
                        exc,
                    )
                    if turn.reactions_made or turn.stickers_made:
                        await _save_assistant(
                            "",
                            provider_messages=_provider_trace_for_history(
                                payload_messages,
                                provider_turn_start,
                                terminal_tool_result=(
                                    "Telegram не подтвердил финальный текст; "
                                    "ход завершён уже выполненным действием."
                                ),
                            ),
                        )
                    raise ReplyDeliveryError(
                        "Telegram не подтвердил доставку ответа"
                    ) from exc
                if delivered_bubbles is not None:
                    if delivered_bubbles:
                        await _save_assistant(
                            "\n".join(delivered_bubbles),
                            delivered_messages=delivered_receipts,
                            sent_mid=sent_mid,
                            provider_message=final_message,
                            provider_messages=provider_final_trace,
                        )
                        _record_reply(
                            sent_mid,
                            target_mid=target_mid,
                            mode="multi",
                            bubbles=len(delivered_bubbles),
                        )
                        return TurnOutcome.DELIVERED
                    if turn.reactions_made or turn.stickers_made:
                        await _save_assistant(
                            "",
                            provider_message=final_message,
                            provider_messages=provider_final_trace,
                        )
                        return TurnOutcome.DELIVERED
                    return TurnOutcome.FAILED if mentioned else TurnOutcome.SILENT
                await _save_assistant(
                    reply,
                    sent_mid=sent_mid,
                    provider_message=final_message,
                    provider_messages=provider_final_trace,
                )
                _record_reply(sent_mid, target_mid=target_mid, mode="text")
                return TurnOutcome.DELIVERED

            except ReplyDeliveryError:
                # Доставка — часть логической транзакции хода. Не повторяем LLM/tools
                # и даём debounce-слою оставить memory sources в waiting.
                raise
            except httpx.ConnectError:
                logger.error("❌ [bright_red]API недоступен![/]")
                api_failures += 1
                if api_failures < MAX_API_RETRIES:
                    await asyncio.sleep(2 ** (api_failures - 1))
                    continue
                await _delete_turn_status()
                await _alert("LLM connection", "API недоступен после всех повторов")
                await _safe_send_error_reply(
                    update,
                    "❌ API недоступен!",
                    mentioned=mentioned,
                )
                return TurnOutcome.FAILED
            except httpx.TimeoutException:
                logger.error("❌ [bright_red]Таймаут запроса к API[/]")
                api_failures += 1
                if api_failures < MAX_API_RETRIES:
                    await asyncio.sleep(2 ** (api_failures - 1))
                    continue
                await _delete_turn_status()
                await _alert("LLM timeout", "таймаут API после всех повторов")
                await _safe_send_error_reply(
                    update,
                    "❌ Таймаут.",
                    mentioned=mentioned,
                )
                return TurnOutcome.FAILED
            except Exception as e:
                logger.exception(f"❌ [bright_red]Ошибка в обработке запроса:[/] {e}")
                api_failures += 1
                if api_failures < MAX_API_RETRIES:
                    await asyncio.sleep(2 ** (api_failures - 1))
                    continue
                await _delete_turn_status()
                await _alert("LLM failure", "обработка запроса завершилась ошибкой", e)
                await _safe_send_error_reply(
                    update,
                    "❌ Ошибка при обработке.",
                    mentioned=mentioned,
                )
                return TurnOutcome.FAILED
