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

    intake = {
        main.handle_message,
        main.handle_media,
        main.handle_video,
        main.handle_sticker,
        main.handle_voice,
        main.handle_document,
        main.handle_poll,
    }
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
    [
        "start",
        "clear",
        "stats",
        "ping",
        "top",
        "dashboard",
        "health",
        "access",
        "allow",
        "deny",
        "steal",
        "addpack",
        "random",
        "summarize",
    ],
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


def test_access_callback_handler_is_registered(monkeypatch):
    app = main.build_telegram_application()
    main.register_handlers(app)

    assert any(
        isinstance(handler, CallbackQueryHandler)
        and handler.callback is main.access_callback
        for handler in _handlers(app)
    )


@pytest.mark.parametrize(
    ("callback_attr", "sample_data"),
    [
        ("dashboard_callback", "dashboard:overview:7d"),
        ("access_callback", "access:view:users:0"),
        ("top_callback", "top:7d:messages"),
        ("clear_callback", "clear:confirm:42"),
        ("random_callback", "random:set:15"),
        ("stats_callback", "stats:refresh"),
        ("health_callback", "health:refresh"),
        ("addpack_callback", "addpack:cancel:MyPack"),
    ],
)
def test_all_gui_callback_handlers_are_registered_with_expected_patterns(
    callback_attr, sample_data
):
    app = main.build_telegram_application()
    main.register_handlers(app)
    expected_callback = getattr(main, callback_attr)

    matching = [
        handler
        for handler in _handlers(app)
        if isinstance(handler, CallbackQueryHandler)
        and handler.callback is expected_callback
    ]
    assert len(matching) == 1
    assert matching[0].pattern is not None
    assert matching[0].pattern.search(sample_data) is not None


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


def test_post_init_registers_scoped_bot_commands_and_survives_scope_failure(
    monkeypatch, caplog
):
    from types import SimpleNamespace

    from telegram import (
        BotCommandScopeAllGroupChats,
        BotCommandScopeAllPrivateChats,
        BotCommandScopeChat,
    )

    monkeypatch.setattr(main, "OWNER_USER_ID", 12345)
    calls = []

    async def fake_set_my_commands(commands, scope=None):
        calls.append(([c.command for c in commands], scope))
        if isinstance(scope, BotCommandScopeChat):
            raise RuntimeError("chat not initiated")

    fake_bot = SimpleNamespace(
        _bot_user=SimpleNamespace(id=999),
        get_updates=None,
        set_my_commands=fake_set_my_commands,
    )
    fake_app = SimpleNamespace(bot=fake_bot)

    with caplog.at_level("WARNING"):
        asyncio.run(main._telegram_post_init(fake_app))

    assert len(calls) == 3
    priv_cmds, priv_scope = calls[0]
    grp_cmds, grp_scope = calls[1]
    owner_cmds, owner_scope = calls[2]

    assert isinstance(priv_scope, BotCommandScopeAllPrivateChats)
    assert priv_cmds == ["start", "clear", "stats", "summarize", "ping"]
    assert isinstance(grp_scope, BotCommandScopeAllGroupChats)
    assert grp_cmds == ["start", "clear", "stats", "random", "summarize", "top", "ping"]
    assert isinstance(owner_scope, BotCommandScopeChat)
    assert owner_scope.chat_id == 12345
    assert owner_cmds == [
        "start",
        "clear",
        "stats",
        "summarize",
        "ping",
        "dashboard",
        "health",
        "access",
        "allow",
        "deny",
        "steal",
        "addpack",
    ]
    assert "Не удалось зарегистрировать меню команд (owner)" in caplog.text


def test_post_init_sets_menu_button_commands_and_handles_failure(caplog):
    from types import SimpleNamespace

    from telegram import MenuButtonCommands

    recorded_buttons = []

    async def fake_set_menu_button(*, menu_button=None):
        recorded_buttons.append(menu_button)

    fake_bot = SimpleNamespace(
        _bot_user=SimpleNamespace(id=999),
        get_updates=None,
        set_my_commands=None,
        set_chat_menu_button=fake_set_menu_button,
    )
    asyncio.run(main._telegram_post_init(SimpleNamespace(bot=fake_bot)))
    assert len(recorded_buttons) == 1
    assert isinstance(recorded_buttons[0], MenuButtonCommands)

    async def failing_set_menu_button(*, menu_button=None):
        raise RuntimeError("menu button rejected")

    failing_bot = SimpleNamespace(
        _bot_user=SimpleNamespace(id=999),
        get_updates=None,
        set_my_commands=None,
        set_chat_menu_button=failing_set_menu_button,
    )
    with caplog.at_level("WARNING"):
        asyncio.run(main._telegram_post_init(SimpleNamespace(bot=failing_bot)))
    assert "Не удалось установить кнопку меню команд" in caplog.text


def test_sync_stickers_on_start_passes_learned_stickers_in_incremental_and_migration(
    monkeypatch, tmp_path
):
    from berangaria import config as app_config
    from berangaria.stickers import store as stickers_store

    sync_file = tmp_path / "stickers.json"
    sync_file.write_text("[]", encoding="utf-8")
    learned = [{"file_unique_id": "u1", "file_id": "f1", "filename": "tg_u1.webp"}]

    monkeypatch.setattr(app_config, "STICKER_ENABLED", True)
    monkeypatch.setattr(app_config, "STICKER_AUTO_SYNC", True)
    monkeypatch.setattr(app_config, "STICKER_SYNC_FILE", str(sync_file))
    monkeypatch.setattr(app_config, "STICKER_SYNC_MAX_PER_START", 0)
    monkeypatch.setattr(app_config, "STICKER_INDEX_VERSION", 3)
    monkeypatch.setattr(main.state, "list_learned_stickers", lambda: learned)

    recorded_calls = []

    def fake_sync(path, **kwargs):
        recorded_calls.append((path, kwargs))
        return {"added": 1, "already": 0, "total": 1}

    monkeypatch.setattr(stickers_store, "sync_from_file", fake_sync)

    # 1. Migration branch (applied < STICKER_INDEX_VERSION).
    set_versions = []
    monkeypatch.setattr(stickers_store, "get_applied_version", lambda: 2)
    monkeypatch.setattr(
        stickers_store, "set_applied_version", lambda v: set_versions.append(v)
    )
    asyncio.run(main.sync_stickers_on_start())
    assert recorded_calls[-1][1]["recreate"] is True
    assert recorded_calls[-1][1]["extra_records"] == learned
    assert set_versions == [3]

    # 2. Incremental branch (applied >= STICKER_INDEX_VERSION).
    monkeypatch.setattr(stickers_store, "get_applied_version", lambda: 3)
    asyncio.run(main.sync_stickers_on_start())
    assert "recreate" not in recorded_calls[-1][1]
    assert recorded_calls[-1][1]["extra_records"] == learned


def test_summarize_scheduled_keys_passes_key_to_summarize_history(monkeypatch):
    from berangaria.chat import llm_client

    seen_keys = []

    async def fake_summarize(history, *, key=None, session_id=None):
        seen_keys.append(key)
        return [{"role": "user", "content": "[Previous conversation summary: ok]", "is_summary": True}]

    monkeypatch.setattr(llm_client, "summarize_history", fake_summarize)
    monkeypatch.setattr(main, "SUMMARY_INTERVAL", 2)
    monkeypatch.setattr(main, "SUMMARY_MIN_EXTRA", 2)
    monkeypatch.setattr(main, "SUMMARY_QUIET_SECONDS", 0.0)
    monkeypatch.setattr(main.state, "save_history", lambda key: True)
    main.state.histories["group_-555"] = [
        {"role": "user", "content": f"m{i}"} for i in range(6)
    ]

    done, postponed = asyncio.run(main._summarize_scheduled_keys(["group_-555"]))
    assert done == 1
    assert postponed == []
    assert seen_keys == ["group_-555"]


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


def test_post_stop_hook_is_registered_and_cancels_tasks_before_bot_shutdown(monkeypatch):
    """M28 + 9a: PTB post_stop cancels background tasks and closes HTTP pools before shutdown."""
    app = main.build_telegram_application()
    assert app.post_stop is main._telegram_post_stop

    events: list[str] = []

    async def fake_close_async():
        events.append("http_async_closed")

    def fake_close_sync():
        events.append("http_sync_closed")

    monkeypatch.setattr(main.http_pool, "close_all_async_clients", fake_close_async)
    monkeypatch.setattr(main.http_pool, "close_all_sync_clients", fake_close_sync)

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
    assert events == [
        "bg_cancelled",
        "http_async_closed",
        "http_sync_closed",
        "bot_shutdown",
    ]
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
        heartbeat_bots = []
        pool_closes = []

        async def _fake_close_async():
            pool_closes.append("async")

        def _fake_close_sync():
            pool_closes.append("sync")

        monkeypatch.setattr(main.http_pool, "close_all_async_clients", _fake_close_async)
        monkeypatch.setattr(main.http_pool, "close_all_sync_clients", _fake_close_sync)
        monkeypatch.setattr(main, "periodic_summarization", lambda bot: _make_job("summary"))
        monkeypatch.setattr(main, "sync_stickers_on_start", lambda: _make_job("stickers"))
        monkeypatch.setattr(main, "periodic_memory_flush", lambda bot: _make_job("memory"))
        monkeypatch.setattr(
            main.polling_diagnostics,
            "polling_heartbeat_loop",
            lambda bot=None: heartbeat_bots.append(bot) or _make_job("heartbeat"),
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
        assert heartbeat_bots == [app.bot]
        assert "async" in pool_closes
        assert "sync" in pool_closes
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
