import asyncio

import pytest
from telegram.ext import CallbackQueryHandler, MessageReactionHandler

from berangaria import app as main


def _handlers(app):
    return [handler for group in app.handlers.values() for handler in group]


def test_passive_handlers_do_not_hold_the_update_slot(monkeypatch):
    """Пассивные хендлеры не должны блокировать единственный слот обновлений.

    Приложение работает с дефолтным SimpleUpdateProcessor(1). Оба этих хендлера
    берут turn-lock чата, поэтому блокирующая регистрация морозит весь бот на
    время LLM-хода в любом одном чате.
    """
    app = main.build_telegram_application()
    main.register_handlers(app)

    passive = {main.handle_message_reaction, main.handle_chat_event}
    found = {}
    for handler in _handlers(app):
        callback = getattr(handler, "callback", None)
        if callback in passive:
            found[callback] = handler

    assert found.keys() == passive, "оба пассивных хендлера должны быть зарегистрированы"
    for callback, handler in found.items():
        assert handler.block is False, f"{callback.__name__} зарегистрирован блокирующим"


def test_message_intake_stays_serialized(monkeypatch):
    """Обратная сторона: приём сообщений остаётся блокирующим.

    Debounce-буфер собирает combined_text в порядке прихода, поэтому
    распараллеливать сам приём (в т.ч. через concurrent_updates) нельзя.
    """
    app = main.build_telegram_application()
    main.register_handlers(app)

    intake = {main.handle_message, main.handle_media, main.handle_video,
              main.handle_sticker, main.handle_voice}
    seen = set()
    for handler in _handlers(app):
        callback = getattr(handler, "callback", None)
        if callback in intake:
            seen.add(callback)
            assert handler.block is not False, (
                f"{callback.__name__} не должен обрабатываться конкурентно"
            )
    assert seen == intake


@pytest.mark.parametrize(
    "command",
    ["start", "clear", "stats", "ping", "top", "dashboard", "random", "summarize"],
)
def test_documented_commands_are_registered(command, monkeypatch):
    app = main.build_telegram_application()
    main.register_handlers(app)

    registered = set()
    for handler in _handlers(app):
        registered |= set(getattr(handler, "commands", None) or ())
    assert command in registered


def test_reaction_handler_is_registered(monkeypatch):
    app = main.build_telegram_application()
    main.register_handlers(app)

    assert any(isinstance(h, MessageReactionHandler) for h in _handlers(app))


def test_dashboard_callback_handler_is_registered(monkeypatch):
    app = main.build_telegram_application()
    main.register_handlers(app)

    assert any(
        isinstance(handler, CallbackQueryHandler)
        and handler.callback is main.dashboard_callback
        for handler in _handlers(app)
    )


def test_build_application_uses_cloud_defaults_without_override(monkeypatch):

    app = main.build_telegram_application()

    assert app.bot.base_url == "https://api.telegram.org/bottest-token"
    assert app.bot.base_file_url == "https://api.telegram.org/file/bottest-token"
    assert app.bot.local_mode is False


def test_readiness_is_registered_as_post_init(caplog):
    app = main.build_telegram_application()

    assert app.post_init is main._telegram_post_init

    with caplog.at_level("INFO"):
        asyncio.run(app.post_init(app))

    assert "Бот запущен" in caplog.text


def test_build_application_raises_media_http_timeouts():
    """Outgoing media uploads need headroom beyond PTB defaults."""

    app = main.build_telegram_application()
    request = app.bot.request
    timeout = request._client.timeout

    assert request.read_timeout == 60.0
    assert timeout.read == 60.0
    assert timeout.write == 60.0
    assert timeout.connect == 10.0
    assert timeout.pool == 5.0
    assert request._media_write_timeout == 120.0


def test_get_updates_http_client_uses_the_same_timeout_budget():
    """getUpdates is a separate HTTPX client; match the outgoing read budget."""

    app = main.build_telegram_application()
    get_updates_request = app.bot._request[0]
    timeout = get_updates_request._client.timeout

    assert get_updates_request.read_timeout == 60.0
    assert timeout.read == 60.0
    assert timeout.write == 60.0
    assert timeout.connect == 10.0
    assert timeout.pool == 5.0
    assert get_updates_request._client_kwargs["limits"].max_connections == 2
    assert get_updates_request is not app.bot.request


def test_post_init_installs_get_updates_probe():
    app = main.build_telegram_application()
    asyncio.run(app.post_init(app))
    assert getattr(app.bot.get_updates, "_berangaria_poll_probe", False) is True


def test_periodic_summarization_awaits_async_cleanup_old_chats(monkeypatch):
    """H13: periodic_summarization must await async state.cleanup_old_chats."""
    sleep_calls = 0
    cleanup_awaited = []

    async def fake_sleep(seconds):
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls > 1:
            raise asyncio.CancelledError

    async def fake_slot():
        return 0

    async def fake_cleanup(*, max_age_hours=72):
        cleanup_awaited.append(max_age_hours)
        return 1

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(main, "run_scheduled_summarization_slot", fake_slot)
    monkeypatch.setattr(main.state, "cleanup_old_chats", fake_cleanup)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.periodic_summarization())

    assert cleanup_awaited == [72]


def test_post_stop_hook_is_registered_and_cancels_tasks_before_bot_shutdown():
    """M28: PTB post_stop cancels background tasks before Application.shutdown closes bot."""
    app = main.build_telegram_application()
    assert app.post_stop is main._telegram_post_stop

    events: list[str] = []

    async def _run():
        started = asyncio.Event()

        async def bg_job():
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                events.append("bg_cancelled")
                raise

        task = asyncio.create_task(bg_job())
        await started.wait()
        app.bot_data[main._BACKGROUND_TASKS_KEY] = [task]

        # PTB's Application.__run invokes post_stop(self) immediately before shutdown().
        await app.post_stop(app)
        assert task.done()
        events.append("bot_shutdown")

    asyncio.run(_run())
    assert events == ["bg_cancelled", "bot_shutdown"]
    assert main._BACKGROUND_TASKS_KEY not in app.bot_data


def test_main_cancels_background_tasks_in_post_stop_and_fallback_on_early_error(
    monkeypatch,
):
    """M28: main() cancels tasks in post_stop before shutdown, and falls back in finally."""
    from types import SimpleNamespace

    from berangaria.memory import pipeline as memory_pipeline

    def _run_main_with_polling(run_polling_impl):
        events: list[str] = []
        created_tasks: list[str] = []

        async def _make_job(name):
            created_tasks.append(name)
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                events.append(f"cancelled:{name}")
                raise

        app = main.build_telegram_application()
        monkeypatch.setattr(main, "build_telegram_application", lambda: app)
        monkeypatch.setattr(main, "register_handlers", lambda _app: None)
        monkeypatch.setattr(main.state, "init_db", lambda: None)
        monkeypatch.setattr(main.memory_store, "initialize_memory", lambda **kw: None)
        monkeypatch.setattr(
            main.state,
            "load_runtime_settings",
            lambda **kw: SimpleNamespace(random_reply_chance=10),
        )
        monkeypatch.setattr(main.state, "load_all_histories", lambda: 0)
        monkeypatch.setattr(main.state, "histories", {})
        monkeypatch.setattr(main, "periodic_summarization", lambda bot: _make_job("summary"))
        monkeypatch.setattr(main, "sync_stickers_on_start", lambda: _make_job("stickers"))
        monkeypatch.setattr(main, "periodic_memory_flush", lambda bot: _make_job("memory"))
        monkeypatch.setattr(
            main.polling_diagnostics,
            "polling_heartbeat_loop",
            lambda: _make_job("heartbeat"),
        )

        async def _noop_wait():
            return None

        async def _noop_process():
            return SimpleNamespace(processed=0, approved=0)

        monkeypatch.setattr(memory_pipeline, "wait_for_memory_worker", _noop_wait)
        monkeypatch.setattr(memory_pipeline, "process_pending_memory", _noop_process)

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        monkeypatch.setattr(app, "run_polling", lambda **kw: run_polling_impl(app, loop, events))
        try:
            main.main()
        finally:
            asyncio.set_event_loop(None)
            loop.close()
        return events, created_tasks

    # 1. Normal stop path: PTB invokes post_stop before closing bot HTTP client.
    def _normal_run_polling(app, loop, events):
        loop.run_until_complete(asyncio.sleep(0))
        loop.run_until_complete(app.post_stop(app))
        events.append("bot_shutdown")

    events, created = _run_main_with_polling(_normal_run_polling)
    assert set(created) == {"summary", "stickers", "memory", "heartbeat"}
    shutdown_idx = events.index("bot_shutdown")
    for name in ("summary", "stickers", "memory", "heartbeat"):
        assert events.index(f"cancelled:{name}") < shutdown_idx

    # 2. Early bootstrap failure before post_stop: finally fallback still cancels all tasks.
    early_events: list[str] = []

    def _early_fail_run_polling(app, loop, events):
        nonlocal early_events
        early_events = events
        loop.run_until_complete(asyncio.sleep(0))
        raise RuntimeError("bootstrap failed")

    with pytest.raises(RuntimeError, match="bootstrap failed"):
        _run_main_with_polling(_early_fail_run_polling)

    assert set(early_events) == {
        "cancelled:summary",
        "cancelled:stickers",
        "cancelled:memory",
        "cancelled:heartbeat",
    }
