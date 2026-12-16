"""Live runtime health snapshot collector for `/health` and the `/dashboard` system tab."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from berangaria import config
from berangaria.analytics import store as analytics_store
from berangaria.chat import media_handlers
from berangaria.core import polling_diagnostics, state, utils
from berangaria.memory import store as memory_store
from berangaria.stickers import store as stickers_store

logger = logging.getLogger(__name__)

# Bounded Qdrant probe timeout so `/health` never stalls the event loop.
QDRANT_PROBE_TIMEOUT_SECONDS: float = 3.0


def _read_file_age_seconds(path: os.PathLike[str] | str) -> float | None:
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return None
    return max(0.0, time.time() - mtime)


def _read_file_size_bytes(path: os.PathLike[str] | str) -> int | None:
    try:
        return int(os.path.getsize(path))
    except OSError:
        return None


def _collect_fs_metrics() -> tuple[float | None, int | None, int | None]:
    """Read heartbeat age plus SQLite DB and log file sizes off the event loop."""
    heartbeat_age = _read_file_age_seconds(polling_diagnostics.LOOP_HEARTBEAT_PATH)
    db_size = _read_file_size_bytes(state.DB_PATH)
    log_size = _read_file_size_bytes(config.LOG_FILE)
    return heartbeat_age, db_size, log_size


def _collect_24h_cache_hit_rate() -> float | None:
    """Compute 24h prompt-cache hit ratio (0.0..1.0), or None when unavailable."""
    try:
        overview = analytics_store.get_overview(period="24h")
    except Exception as exc:
        logger.warning("Health probe: не удалось получить 24h analytics overview: %s", exc)
        return None
    if not isinstance(overview, dict) or not overview:
        return None
    prompt_tokens = int(overview.get("prompt_tokens") or 0)
    if prompt_tokens <= 0:
        return None
    cached_tokens = int(overview.get("cached_tokens") or 0)
    return min(1.0, max(0.0, cached_tokens / prompt_tokens))


def _collect_sqlite_memory_stats() -> tuple[dict[str, int], int, int]:
    """Collect SQLite memory queue counts, learned sticker count, and index version."""
    fallback_queue = {
        "waiting": 0,
        "pending": 0,
        "processing": 0,
        "dead": 0,
        "needs_reconcile": 0,
        "total_facts": 0,
    }
    try:
        raw_queue = state.get_memory_queue_summary()
        queue = {
            key: int(raw_queue.get(key, 0) or 0)
            for key in fallback_queue
        } if isinstance(raw_queue, dict) else dict(fallback_queue)
    except Exception as exc:
        logger.warning("Health probe: не удалось прочитать сводку очереди памяти: %s", exc)
        queue = dict(fallback_queue)

    try:
        learned_stickers_count = int(state.count_learned_stickers())
    except Exception as exc:
        logger.warning("Health probe: не удалось посчитать learned_stickers: %s", exc)
        learned_stickers_count = 0

    try:
        applied_version = int(stickers_store.get_applied_version())
    except Exception as exc:
        logger.warning("Health probe: не удалось прочитать версию индекса стикеров: %s", exc)
        applied_version = 0

    return queue, learned_stickers_count, applied_version


def _mem0_collection_name() -> str:
    vector_store = config.MEM0_CONFIG.get("vector_store")
    if isinstance(vector_store, dict):
        vector_cfg = vector_store.get("config")
        if isinstance(vector_cfg, dict):
            name = str(vector_cfg.get("collection_name") or "").strip()
            if name:
                return name
    return "mem0"


def _count_mem0_points() -> int | None:
    """Count vectors in Mem0's Qdrant collection without colliding on local locks."""
    collection_name = _mem0_collection_name()
    mem0_instance = memory_store.memory
    vector_store = (
        getattr(mem0_instance, "vector_store", None)
        if mem0_instance is not None
        else None
    )
    client = getattr(vector_store, "client", None)
    if client is None:
        if config.QDRANT_PATH:
            # Embedded Qdrant uses an exclusive folder lock on QDRANT_PATH/mem0.
            return None
        client = stickers_store.get_client()

    if not client.collection_exists(collection_name):
        return 0
    return int(client.count(collection_name, exact=True).count)


def _probe_qdrant() -> tuple[int | None, int | None]:
    """Run blocking Qdrant count queries for stickers and Mem0 collections."""
    sticker_count = int(stickers_store.collection_count())
    try:
        mem0_facts_count = _count_mem0_points()
    except Exception as exc:
        logger.warning("Health probe: не удалось посчитать точки Mem0 в Qdrant: %s", exc)
        mem0_facts_count = None
    return sticker_count, mem0_facts_count


async def _run_qdrant_probe() -> tuple[str, float, int | None, int | None]:
    """Execute the Qdrant probe in a worker thread with a hard timeout."""
    started = time.perf_counter()
    try:
        sticker_count, mem0_facts_count = await asyncio.wait_for(
            asyncio.to_thread(_probe_qdrant),
            timeout=QDRANT_PROBE_TIMEOUT_SECONDS,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return "ok", latency_ms, sticker_count, mem0_facts_count
    except TimeoutError:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        logger.warning("Health probe: Qdrant timeout (%.0f ms)", latency_ms)
        return "timeout", latency_ms, None, None
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        logger.warning("Health probe: Qdrant error (%.0f ms): %s", latency_ms, exc)
        return "error", latency_ms, None, None


def _resolve_next_summary(
    next_summary_run: Callable[[], datetime | None] | None,
) -> dict[str, Any]:
    provider = next_summary_run if next_summary_run is not None else utils.next_summary_run
    try:
        next_at = provider()
    except Exception as exc:
        logger.warning("Health probe: не удалось вычислить время следующей суммаризации: %s", exc)
        return {"next_run_at": None, "next_run_in_seconds": None}

    if isinstance(next_at, datetime):
        local_target = (
            next_at.astimezone(config.BOT_TZ)
            if next_at.tzinfo is not None
            else next_at.replace(tzinfo=config.BOT_TZ)
        )
        in_seconds = max(0.0, (local_target - utils.now_local()).total_seconds())
        return {
            "next_run_at": local_target,
            "next_run_in_seconds": in_seconds,
        }

    if isinstance(next_at, (int, float)) and not isinstance(next_at, bool):
        in_seconds = max(0.0, float(next_at) - time.time())
        return {
            "next_run_at": float(next_at),
            "next_run_in_seconds": in_seconds,
        }

    return {
        "next_run_at": next_at,
        "next_run_in_seconds": None,
    }


async def collect_health_snapshot(
    *,
    next_summary_run: Callable[[], datetime | None] | None = None,
) -> dict[str, Any]:
    """Collect a live health snapshot matching ``analytics_ui.render_health_report``."""
    poll_snap = polling_diagnostics.snapshot()
    last_error_at = getattr(poll_snap, "last_error_at", None)
    last_error_age_seconds = (
        max(0.0, time.time() - float(last_error_at))
        if isinstance(last_error_at, (int, float)) and not isinstance(last_error_at, bool)
        else None
    )

    (
        (heartbeat_age, db_size_bytes, log_size_bytes),
        cache_hit_rate_24h,
        (queue_summary, learned_stickers_count, applied_version),
        (qdrant_status, qdrant_latency_ms, sticker_count, mem0_facts_count),
    ) = await asyncio.gather(
        asyncio.to_thread(_collect_fs_metrics),
        asyncio.to_thread(_collect_24h_cache_hit_rate),
        asyncio.to_thread(_collect_sqlite_memory_stats),
        _run_qdrant_probe(),
    )

    sqlite_facts_count = int(queue_summary.get("total_facts", 0))
    facts_drift = (
        mem0_facts_count - sqlite_facts_count
        if mem0_facts_count is not None
        else None
    )
    target_version = int(
        getattr(stickers_store, "STICKER_INDEX_VERSION", config.STICKER_INDEX_VERSION)
    )

    return {
        "polling": {
            "uptime_seconds": getattr(poll_snap, "uptime_seconds", None),
            "seconds_since_poll": getattr(poll_snap, "seconds_since_poll", None),
            "polls_seen": getattr(poll_snap, "polls_seen", 0),
            "seconds_since_update": getattr(poll_snap, "seconds_since_update", None),
            "heartbeat_age_seconds": heartbeat_age,
            "last_error_type": getattr(poll_snap, "last_error_type", None),
            "last_error_age_seconds": last_error_age_seconds,
        },
        "llm": {
            "provider": config.CHAT_PROVIDER,
            "model": config.MODEL,
            "cache_hit_rate_24h": cache_hit_rate_24h,
        },
        "memory": {
            "mem0_initialized": memory_store.memory is not None,
            "qdrant_status": qdrant_status,
            "qdrant_latency_ms": qdrant_latency_ms,
            "sticker_count": sticker_count,
            "learned_stickers_count": learned_stickers_count,
            "sticker_applied_version": applied_version,
            "sticker_target_version": target_version,
            "mem0_facts_count": mem0_facts_count,
            "sqlite_facts_count": sqlite_facts_count,
            "facts_drift": facts_drift,
            "queue": {
                "waiting": int(queue_summary.get("waiting", 0)),
                "pending": int(queue_summary.get("pending", 0)),
                "processing": int(queue_summary.get("processing", 0)),
                "dead": int(queue_summary.get("dead", 0)),
                "needs_reconcile": int(queue_summary.get("needs_reconcile", 0)),
            },
        },
        "caches": {
            "histories": len(state.histories),
            "media_image_cache": len(state.media_image_cache),
            "media_image_cache_max": state.MEDIA_IMAGE_CACHE_MAX,
            "media_description_cache": len(state.media_description_cache),
            "media_description_cache_max": state.MEDIA_CACHE_MAX,
            "message_buffer": len(state.message_buffer),
            "album_buffer": len(media_handlers.album_buffer),
        },
        "storage": {
            "db_size_bytes": db_size_bytes,
            "log_size_bytes": log_size_bytes,
        },
        "summary": _resolve_next_summary(next_summary_run),
    }
