"""Tests for polling identity and heartbeat helpers."""

import asyncio
import logging
from types import SimpleNamespace

from telegram.error import TimedOut

from berangaria.core import polling_diagnostics as pd


def setup_function(_fn):
    pd.reset_for_tests()


def test_format_context_includes_host_and_pid():
    pd.mark_started(bot_id=8516262902)
    text = pd.format_context()
    assert "bot_id=8516262902" in text
    assert "pid=" in text
    assert "host=" in text
    assert "since_update=never" in text
    assert "updates=0" in text


def test_mark_update_received_advances_counter():
    pd.mark_started(bot_id=1)
    pd.mark_update_received()
    pd.mark_update_received()
    snap = pd.snapshot()
    assert snap.updates_seen == 2
    assert snap.last_update_at is not None
    assert "never" not in pd.format_context().split("since_update=")[1].split()[0]


def test_heartbeat_emits_info_and_writes_stamp(tmp_path, monkeypatch, caplog):
    stamp = tmp_path / "loop_heartbeat"
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", stamp)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)
        if len(sleeps) >= 2:
            raise asyncio.CancelledError()

    pd.mark_started(bot_id=42)
    with caplog.at_level(logging.INFO):
        try:
            asyncio.run(pd.polling_heartbeat_loop(sleep=fake_sleep))
        except asyncio.CancelledError:
            pass

    assert sleeps[0] == pd.HEARTBEAT_INTERVAL_SECONDS
    assert stamp.is_file()
    assert any("Polling heartbeat" in r.message for r in caplog.records)


def test_get_updates_probe_tracks_empty_polls_and_surfaces_pool_timeout(caplog):
    calls = 0

    async def fake_get_updates(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ()
        raise TimedOut("Pool timeout: All connections in the connection pool are occupied.")

    bot = SimpleNamespace(get_updates=fake_get_updates)
    pd.mark_started(bot_id=77)
    pd.install_get_updates_probe(bot)
    # Installing twice is idempotent.
    pd.install_get_updates_probe(bot)

    assert asyncio.run(bot.get_updates()) == ()
    snap = pd.snapshot()
    assert snap.polls_seen == 1
    assert snap.last_poll_at is not None
    assert "polls=1" in pd.format_context()

    with caplog.at_level(logging.WARNING):
        try:
            asyncio.run(bot.get_updates())
        except TimedOut:
            pass
        try:
            asyncio.run(bot.get_updates())
        except TimedOut:
            pass

    warnings = [r for r in caplog.records if "PoolTimeout" in r.message]
    # Throttled to once per _POOL_TIMEOUT_WARN_INTERVAL_SECONDS.
    assert len(warnings) == 1
    assert pd.snapshot().last_error_type == "TimedOut"


def test_heartbeat_exits_when_get_updates_stalls_beyond_threshold(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", tmp_path / "loop_heartbeat")
    pd.mark_started(bot_id=99)
    pd.mark_poll_completed()
    # Simulate getUpdates frozen longer than STALE_POLL_EXIT_SECONDS.
    monkeypatch.setattr(
        pd, "_last_poll_at", pd.snapshot().last_poll_at - (pd.STALE_POLL_EXIT_SECONDS + 30)
    )

    exits = []

    async def fake_sleep(_delay):
        return None

    with caplog.at_level(logging.WARNING):
        asyncio.run(pd.polling_heartbeat_loop(sleep=fake_sleep, exit_fn=exits.append))

    assert exits == [1]
    assert any(r.levelno == logging.CRITICAL and "Polling stalled" in r.message for r in caplog.records)


def test_heartbeat_does_not_exit_on_quiet_night_when_polls_succeed(tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", tmp_path / "loop_heartbeat")
    pd.mark_started(bot_id=99)
    # Started hours ago with zero user updates, but getUpdates returned 5s ago.
    monkeypatch.setattr(pd, "_started_at", pd.snapshot().started_at - 10_000)
    pd.mark_poll_completed()

    exits = []
    ticks = 0

    async def fake_sleep(_delay):
        nonlocal ticks
        ticks += 1
        if ticks >= 2:
            raise asyncio.CancelledError()

    try:
        asyncio.run(pd.polling_heartbeat_loop(sleep=fake_sleep, exit_fn=exits.append))
    except asyncio.CancelledError:
        pass

    assert exits == []


def test_get_updates_probe_backs_off_after_read_timeout_and_skips_shutdown(
    monkeypatch, caplog
):
    import datetime as dt

    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(pd.asyncio, "sleep", fake_sleep)

    async def fake_get_updates(*args, **kwargs):
        raise TimedOut("Timed out")

    bot = SimpleNamespace(get_updates=fake_get_updates)
    pd.mark_started(bot_id=77)
    pd.install_get_updates_probe(bot)

    with caplog.at_level(logging.WARNING):
        try:
            asyncio.run(bot.get_updates(timeout=10))
        except TimedOut:
            pass
        try:
            asyncio.run(bot.get_updates(timeout=dt.timedelta(seconds=0)))
        except TimedOut:
            pass

    assert sleeps == [pd.TIMED_OUT_RETRY_BACKOFF_SECONDS]
    assert pd.snapshot().last_error_type == "TimedOut"
    assert sum("getUpdates TimedOut" in r.message for r in caplog.records) == 2


def test_record_conflict_escalates_on_streak_and_resets_on_successful_poll():
    assert pd.record_conflict(now=100.0) == (1, False)
    assert pd.record_conflict(now=105.0) == (2, False)
    # A successful poll clears transient self-conflict streak.
    pd.mark_poll_completed()
    assert pd.record_conflict(now=110.0) == (1, False)
    # Old conflicts outside CONFLICT_WINDOW_SECONDS expire.
    assert pd.record_conflict(now=200.0) == (1, False)
    assert pd.record_conflict(now=205.0) == (2, False)
    assert pd.record_conflict(now=210.0) == (3, True)


def test_heartbeat_skips_touch_loop_beat_when_exiting_on_poll_stall(
    tmp_path, monkeypatch
):
    """M28: exiting on poll stall must not refresh /data/loop_heartbeat."""
    stamp = tmp_path / "loop_heartbeat"
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", stamp)
    pd.mark_started(bot_id=99)
    # Remove the startup stamp so any write during the stall-exit tick is detected.
    stamp.unlink()
    monkeypatch.setattr(
        pd, "_started_at", pd.snapshot().started_at - (pd.STALE_POLL_EXIT_SECONDS + 30)
    )

    exits = []

    async def fake_sleep(_delay):
        return None

    asyncio.run(pd.polling_heartbeat_loop(sleep=fake_sleep, exit_fn=exits.append))

    assert exits == [1]
    assert not stamp.exists()


def test_heartbeat_warns_when_zero_polls_completed_beyond_stale_threshold(
    tmp_path, monkeypatch, caplog
):
    """M28: emit stale-poll warning at STALE_POLL_SECONDS even if 0 polls ever finished."""
    stamp = tmp_path / "loop_heartbeat"
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", stamp)
    pd.mark_started(bot_id=99)
    # 0 polls completed (last_poll_at is None), uptime between 15m warning and 30m exit.
    monkeypatch.setattr(
        pd, "_started_at", pd.snapshot().started_at - (pd.STALE_POLL_SECONDS + 30)
    )

    exits = []
    ticks = 0

    async def fake_sleep(_delay):
        nonlocal ticks
        ticks += 1
        if ticks >= 2:
            raise asyncio.CancelledError()

    with caplog.at_level(logging.WARNING):
        try:
            asyncio.run(pd.polling_heartbeat_loop(sleep=fake_sleep, exit_fn=exits.append))
        except asyncio.CancelledError:
            pass

    assert exits == []
    assert stamp.is_file()
    assert any(
        r.levelno == logging.WARNING and "Polling stalled" in r.message
        for r in caplog.records
    )


def test_heartbeat_stall_exit_notifies_owner_before_exit(tmp_path, monkeypatch):
    stamp = tmp_path / "loop_heartbeat"
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", stamp)
    pd.mark_started(bot_id=99)
    pd.mark_poll_completed()
    monkeypatch.setattr(
        pd,
        "_last_poll_at",
        pd.snapshot().last_poll_at - (pd.STALE_POLL_EXIT_SECONDS + 45),
    )

    events = []
    captured = {}

    async def fake_notify_owner(bot, *, category, message, detail=None, **kwargs):
        events.append("notify")
        captured.update(
            bot=bot,
            category=category,
            message=message,
            detail=detail,
        )
        return True

    def fake_exit(code):
        events.append(("exit", code))

    async def fake_sleep(_delay):
        return None

    fake_bot = object()
    monkeypatch.setattr(pd.alerts, "notify_owner", fake_notify_owner)

    asyncio.run(
        pd.polling_heartbeat_loop(
            sleep=fake_sleep,
            exit_fn=fake_exit,
            bot=fake_bot,
        )
    )

    assert events == ["notify", ("exit", 1)]
    assert captured["bot"] is fake_bot
    assert captured["category"] == "Polling stall"
    # Volatile fields must live in `detail`, never in `message` (stable cooldown fingerprint).
    for volatile_key in ("uptime=", "since_poll=", "since_update=", "pid=", "host="):
        assert volatile_key not in captured["message"]
        assert volatile_key in captured["detail"]


def test_heartbeat_stall_exit_still_exits_when_notify_owner_fails(
    tmp_path, monkeypatch, caplog
):
    stamp = tmp_path / "loop_heartbeat"
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", stamp)
    pd.mark_started(bot_id=99)
    stamp.unlink()
    monkeypatch.setattr(
        pd,
        "_started_at",
        pd.snapshot().started_at - (pd.STALE_POLL_EXIT_SECONDS + 30),
    )

    async def failing_notify(*args, **kwargs):
        raise RuntimeError("telegram unreachable")

    exits = []

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(pd.alerts, "notify_owner", failing_notify)

    with caplog.at_level(logging.ERROR):
        asyncio.run(
            pd.polling_heartbeat_loop(
                sleep=fake_sleep,
                exit_fn=exits.append,
                bot=object(),
            )
        )

    assert exits == [1]
    assert not stamp.exists()
    assert "Polling stall notify не удался" in caplog.text


def test_heartbeat_stall_exit_skips_notify_when_bot_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "LOOP_HEARTBEAT_PATH", tmp_path / "loop_heartbeat")
    pd.mark_started(bot_id=99)
    monkeypatch.setattr(
        pd,
        "_started_at",
        pd.snapshot().started_at - (pd.STALE_POLL_EXIT_SECONDS + 30),
    )

    called = []

    async def spy_notify(*args, **kwargs):
        called.append(True)
        return True

    exits = []

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(pd.alerts, "notify_owner", spy_notify)
    asyncio.run(pd.polling_heartbeat_loop(sleep=fake_sleep, exit_fn=exits.append))

    assert called == []
    assert exits == [1]
