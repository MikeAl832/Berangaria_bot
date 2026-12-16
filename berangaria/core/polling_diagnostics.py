"""Process-local polling identity, heartbeat stamp, and Conflict context."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

from berangaria.core import alerts
from berangaria.core.logging_setup import flush_log_handlers
from berangaria.core.paths import project_path

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SECONDS = 600.0
# Real polling stall: getUpdates has not returned (even empty) for this long.
STALE_POLL_SECONDS = 15 * 60
# Exit after this long without any successful getUpdates return so supervisor /
# Docker restart:always can recover a wedged poller. Quiet nights still return
# empty getUpdates every ~10s, so this only fires on an actual polling stall.
STALE_POLL_EXIT_SECONDS = 30 * 60
# Pause briefly after a long-poll TimedOut before PTB's 0s immediate retry so
# an in-flight/stalled upstream getUpdates finishes tearing down instead of
# colliding with the retry and triggering a self-inflicted HTTP 409 Conflict.
TIMED_OUT_RETRY_BACKOFF_SECONDS = 4.0
# Escalate Conflict to owner alert + os._exit(1) only when it repeats without
# an intervening successful poll (a real second instance, not a one-off blip).
CONFLICT_ESCALATION_THRESHOLD = 3
CONFLICT_WINDOW_SECONDS = 60.0
_POOL_TIMEOUT_WARN_INTERVAL_SECONDS = 60.0
_POLL_PROBE_MARKER = "_berangaria_poll_probe"
_POLL_STALL_OWNER_MESSAGE = (
    "getUpdates не отвечает дольше порога; процесс выходит для авторестарта."
)


def _default_heartbeat_path() -> Path:
    explicit = os.environ.get("BOT_LOOP_HEARTBEAT_PATH")
    if explicit:
        return Path(explicit)
    db_path = project_path(os.environ.get("BOT_DB_PATH") or "bot_state.db")
    return Path(db_path).parent / "loop_heartbeat"


LOOP_HEARTBEAT_PATH = _default_heartbeat_path()


@dataclass(frozen=True)
class PollingSnapshot:
    hostname: str
    pid: int
    bot_id: int | None
    started_at: float | None
    last_update_at: float | None
    last_error_at: float | None
    last_error_type: str | None
    updates_seen: int
    last_poll_at: float | None = None
    polls_seen: int = 0

    @property
    def uptime_seconds(self) -> float | None:
        if self.started_at is None:
            return None
        return max(0.0, time.time() - self.started_at)

    @property
    def seconds_since_update(self) -> float | None:
        if self.last_update_at is None:
            return None
        return max(0.0, time.time() - self.last_update_at)

    @property
    def seconds_since_poll(self) -> float | None:
        if self.last_poll_at is None:
            return None
        return max(0.0, time.time() - self.last_poll_at)


_started_at: float | None = None
_bot_id: int | None = None
_last_update_at: float | None = None
_last_poll_at: float | None = None
_last_error_at: float | None = None
_last_error_type: str | None = None
_updates_seen: int = 0
_polls_seen: int = 0
_last_pool_timeout_warn_at: float = 0.0
_conflict_timestamps: list[float] = []


def reset_for_tests() -> None:
    """Clear process-local counters between unit tests."""
    global _started_at, _bot_id, _last_update_at, _last_poll_at
    global _last_error_at, _last_error_type, _updates_seen, _polls_seen
    global _last_pool_timeout_warn_at
    _started_at = None
    _bot_id = None
    _last_update_at = None
    _last_poll_at = None
    _last_error_at = None
    _last_error_type = None
    _updates_seen = 0
    _polls_seen = 0
    _last_pool_timeout_warn_at = 0.0
    _conflict_timestamps.clear()


def touch_loop_beat() -> None:
    """Best-effort mtime stamp for optional container healthcheck."""
    try:
        LOOP_HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOOP_HEARTBEAT_PATH.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    except OSError:
        pass


def mark_started(*, bot_id: int | None = None) -> PollingSnapshot:
    """Stamp process identity when Application is ready to poll."""
    global _started_at, _bot_id
    _started_at = time.time()
    if bot_id is not None:
        _bot_id = int(bot_id)
    touch_loop_beat()
    snap = snapshot()
    logger.info(
        "📡 Polling identity: host=%s pid=%s bot_id=%s",
        snap.hostname,
        snap.pid,
        snap.bot_id if snap.bot_id is not None else "?",
    )
    return snap


def mark_update_received() -> None:
    """Record that Telegram delivered an update to this process."""
    global _last_update_at, _updates_seen
    _last_update_at = time.time()
    _updates_seen += 1


def mark_poll_completed() -> None:
    """Record that a getUpdates request completed (including empty responses)."""
    global _last_poll_at, _polls_seen
    _last_poll_at = time.time()
    _polls_seen += 1
    _conflict_timestamps.clear()


def record_conflict(*, now: float | None = None) -> tuple[int, bool]:
    """Track consecutive getUpdates Conflicts within ``CONFLICT_WINDOW_SECONDS``.

    Returns ``(count_in_window, should_escalate)``. A successful poll clears
    the streak via ``mark_poll_completed()``.
    """
    clock = time.time() if now is None else now
    cutoff = clock - CONFLICT_WINDOW_SECONDS
    _conflict_timestamps[:] = [ts for ts in _conflict_timestamps if ts >= cutoff]
    _conflict_timestamps.append(clock)
    count = len(_conflict_timestamps)
    return count, count >= CONFLICT_ESCALATION_THRESHOLD


def mark_error(error: BaseException | None) -> None:
    """Record the latest polling/handler transport error type."""
    global _last_error_at, _last_error_type
    _last_error_at = time.time()
    _last_error_type = type(error).__name__ if error is not None else "unknown"


def _is_pool_timeout_error(exc: BaseException) -> bool:
    return "pool timeout" in str(exc).lower()


def _is_timed_out_error(exc: BaseException) -> bool:
    from telegram.error import TimedOut

    return isinstance(exc, TimedOut)


def _is_zero_timeout_poll(kwargs: dict) -> bool:
    """True for PTB's graceful-shutdown ``get_updates(timeout=0)`` call."""
    timeout = kwargs.get("timeout")
    if timeout is None:
        return False
    if hasattr(timeout, "total_seconds"):
        return timeout.total_seconds() <= 0
    try:
        return float(timeout) <= 0
    except (TypeError, ValueError):
        return False


def install_get_updates_probe(bot) -> None:
    """Wrap ``bot.get_updates`` to track poll liveness and soften TimedOut retries.

    PTB's ``network_retry_loop`` silently swallows ``TimedOut`` (both
    ``ReadTimeout`` and ``PoolTimeout``) at DEBUG level and retries with
    ``cur_interval=0`` (immediate retry), which can collide with a still-dying
    upstream long-poll and trigger a self-inflicted HTTP 409 Conflict. This
    probe records completed polls, logs ``TimedOut`` warnings, and sleeps
    briefly after a long-poll read timeout before PTB retries.
    """
    orig = getattr(bot, "get_updates", None)
    if orig is None or getattr(orig, _POLL_PROBE_MARKER, False):
        return

    @functools.wraps(orig)
    async def _probed_get_updates(*args, **kwargs):
        global _last_pool_timeout_warn_at
        try:
            updates = await orig(*args, **kwargs)
        except Exception as exc:
            if _is_pool_timeout_error(exc):
                mark_error(exc)
                now = time.time()
                if now - _last_pool_timeout_warn_at >= _POOL_TIMEOUT_WARN_INTERVAL_SECONDS:
                    _last_pool_timeout_warn_at = now
                    logger.warning(
                        "📡 getUpdates PoolTimeout (слоты пула заняты): %s | %s",
                        exc,
                        format_context(exc),
                    )
            elif _is_timed_out_error(exc):
                mark_error(exc)
                backoff = (
                    0.0
                    if _is_zero_timeout_poll(kwargs)
                    else TIMED_OUT_RETRY_BACKOFF_SECONDS
                )
                logger.warning(
                    "📡 getUpdates TimedOut (пауза %.1fс перед повтором): %s | %s",
                    backoff,
                    exc,
                    format_context(exc),
                )
                if backoff > 0:
                    await asyncio.sleep(backoff)
            raise
        mark_poll_completed()
        return updates

    setattr(_probed_get_updates, _POLL_PROBE_MARKER, True)
    # ExtBot inherits TelegramObject._frozen=True, which blocks plain setattr
    # on public attributes even though instances have a normal __dict__.
    object.__setattr__(bot, "get_updates", _probed_get_updates)


def snapshot() -> PollingSnapshot:
    return PollingSnapshot(
        hostname=socket.gethostname(),
        pid=os.getpid(),
        bot_id=_bot_id,
        started_at=_started_at,
        last_update_at=_last_update_at,
        last_error_at=_last_error_at,
        last_error_type=_last_error_type,
        updates_seen=_updates_seen,
        last_poll_at=_last_poll_at,
        polls_seen=_polls_seen,
    )


def format_context(error: BaseException | None = None) -> str:
    """Compact one-line context for logs and Conflict alert details."""
    snap = snapshot()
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
    since_poll = (
        f"{snap.seconds_since_poll:.0f}s"
        if snap.seconds_since_poll is not None
        else "never"
    )
    err_bit = ""
    if error is not None:
        err_bit = f" err={type(error).__name__}"
    elif snap.last_error_type:
        age = (
            f"{max(0.0, time.time() - snap.last_error_at):.0f}s"
            if snap.last_error_at is not None
            else "?"
        )
        err_bit = f" last_err={snap.last_error_type}@{age}"
    return (
        f"host={snap.hostname} pid={snap.pid} bot_id="
        f"{snap.bot_id if snap.bot_id is not None else '?'} "
        f"uptime={uptime} since_update={since_update} "
        f"updates={snap.updates_seen} since_poll={since_poll} "
        f"polls={snap.polls_seen}{err_bit}"
    )


def poll_stall_should_exit(*, now: float | None = None) -> bool:
    """True when getUpdates has not completed for STALE_POLL_EXIT_SECONDS."""
    snap = snapshot()
    clock = time.time() if now is None else now
    if snap.last_poll_at is not None:
        return (clock - snap.last_poll_at) > STALE_POLL_EXIT_SECONDS
    if snap.started_at is None:
        return False
    return (clock - snap.started_at) > STALE_POLL_EXIT_SECONDS


async def polling_heartbeat_loop(
    sleep=None, *, exit_fn=None, bot=None
) -> None:
    """Periodic INFO heartbeat, loop stamp, and stuck-polling exit guard."""
    sleeper = sleep if sleep is not None else asyncio.sleep
    killer = exit_fn if exit_fn is not None else os._exit
    while True:
        await sleeper(HEARTBEAT_INTERVAL_SECONDS)
        try:
            ctx = format_context()
            logger.info("📡 Polling heartbeat: %s", ctx)
            if poll_stall_should_exit():
                logger.critical(
                    "📡 Polling stalled beyond %.0fс без ответа getUpdates — "
                    "выходим для авторестарта | %s",
                    STALE_POLL_EXIT_SECONDS,
                    ctx,
                )
                flush_log_handlers()
                try:
                    if bot is not None:
                        await asyncio.wait_for(
                            alerts.notify_owner(
                                bot,
                                category="Polling stall",
                                message=_POLL_STALL_OWNER_MESSAGE,
                                detail=ctx,
                            ),
                            timeout=8.0,
                        )
                except asyncio.CancelledError:
                    logger.critical(
                        "Polling stall notify cancelled; всё равно выходим | %s",
                        ctx,
                    )
                except Exception:
                    logger.exception(
                        "Polling stall notify не удался; всё равно выходим | %s",
                        ctx,
                    )
                finally:
                    flush_log_handlers()
                    killer(1)
                return
            touch_loop_beat()
            snap = snapshot()
            stale_for = (
                snap.seconds_since_poll
                if snap.seconds_since_poll is not None
                else snap.uptime_seconds
            )
            if stale_for is not None and stale_for >= STALE_POLL_SECONDS:
                logger.warning(
                    "📡 Polling stalled: нет успешного getUpdates уже %.0fс "
                    "(порог %.0fс) | %s",
                    stale_for,
                    STALE_POLL_SECONDS,
                    ctx,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Polling heartbeat failed")
