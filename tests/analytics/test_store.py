from berangaria.analytics import store


def test_durable_overview_and_chat_scoped_leaderboards(isolated_db):
    now = 1_800_000_000.0
    store.record_event(
        "user_message",
        chat_id=-100,
        chat_type="supergroup",
        actor_id=1,
        actor_name="Аня",
        occurred_at=now,
    )
    store.record_event(
        "user_message",
        chat_id=-100,
        chat_type="supergroup",
        actor_id=1,
        actor_name="Аня",
        occurred_at=now + 1,
    )
    store.record_event(
        "user_message",
        chat_id=-100,
        chat_type="supergroup",
        actor_id=2,
        actor_name="Борис",
        occurred_at=now + 2,
    )
    store.record_event(
        "user_message",
        chat_id=-100,
        chat_type="supergroup",
        actor_id=99,
        actor_name="Другой бот",
        actor_kind="bot",
        occurred_at=now + 3,
    )
    store.record_event(
        "assistant_reply",
        chat_id=-100,
        chat_type="supergroup",
        target_user_id=2,
        target_user_name="Борис",
        occurred_at=now + 4,
    )
    store.record_event(
        "bot_reaction",
        chat_id=-100,
        chat_type="supergroup",
        target_user_id=1,
        target_user_name="Аня",
        occurred_at=now + 5,
    )
    store.record_event(
        "user_message",
        chat_id=-200,
        chat_type="supergroup",
        actor_id=3,
        actor_name="Чужой чат",
        occurred_at=now + 6,
    )
    store.record_llm_usage(
        chat_id=-100,
        chat_type="supergroup",
        user_id=1,
        user_name="Аня",
        provider="test",
        model="test-model",
        prompt_tokens=100,
        cached_tokens=80,
        cache_write_tokens=0,
        completion_tokens=20,
        total_tokens=120,
        cost_usd=0.000123,
        occurred_at=now + 7,
    )

    overview = store.get_overview("all", chat_id=-100)
    assert overview == {
        "messages": 3,
        "active_users": 2,
        "assistant_replies": 1,
        "bot_reactions": 1,
        "incoming_reactions": 0,
        "requests": 1,
        "prompt_tokens": 100,
        "cached_tokens": 80,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cost_microusd": 123,
        "summary_calls": 0,
        "summary_cost_microusd": 0,
        "summary_cost_usd": 0.0,
    }

    leaders = store.get_leaderboards("all", chat_id=-100)
    assert [(row["name"], row["value"]) for row in leaders["messages"]] == [
        ("Аня", 2),
        ("Борис", 1),
    ]
    assert leaders["replies"][0]["user_id"] == 2
    assert leaders["bot_reactions"][0]["user_id"] == 1
    assert leaders["cost"][0]["value"] == 123


def test_alerts_are_grouped_by_fingerprint(isolated_db):
    assert store.record_alert(category="LLM", fingerprint="same", message="timeout")
    assert store.record_alert(category="LLM", fingerprint="same", message="timeout")
    assert store.record_alert(category="DB", fingerprint="other", message="locked")

    rows = store.get_recent_alerts("all")

    grouped = {row["category"]: row for row in rows}
    assert grouped["LLM"]["count"] == 2
    assert grouped["DB"]["count"] == 1


def test_recording_is_disabled_until_current_database_schema_is_ready(tmp_path, monkeypatch):
    from berangaria.core import state

    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "not-initialized.db"))

    assert not store.record_event(
        "user_message",
        chat_id=1,
        chat_type="private",
        actor_id=1,
        actor_name="Аня",
    )


def test_record_alert_logs_when_schema_is_not_ready(tmp_path, monkeypatch, caplog):
    from berangaria.core import state

    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "not-initialized.db"))

    with caplog.at_level("ERROR"):
        assert not store.record_alert(
            category="Telegram Conflict",
            fingerprint="abc",
            message="dual poller",
        )

    assert "схема не готова" in caplog.text


def test_init_schema_drops_unused_event_indexes_and_keeps_usage_user_index(isolated_db):
    from berangaria.core import state

    def _index_names() -> set[str]:
        rows = state._db_execute(
            "SELECT name FROM sqlite_master WHERE type='index'",
            fetch=True,
        )
        return {str(row[0]) for row in (rows or [])}

    # Fresh schema must not create the two unused event indexes, but keeps user usage index.
    initial = _index_names()
    assert "idx_analytics_events_actor_time" not in initial
    assert "idx_analytics_events_target_time" not in initial
    assert "idx_analytics_usage_user_time" in initial

    # Simulate an existing DB that still has both legacy indexes; init_db() drops them.
    state._db_execute(
        "CREATE INDEX idx_analytics_events_actor_time "
        "ON analytics_events(actor_id, occurred_at)"
    )
    state._db_execute(
        "CREATE INDEX idx_analytics_events_target_time "
        "ON analytics_events(target_user_id, occurred_at)"
    )
    assert {
        "idx_analytics_events_actor_time",
        "idx_analytics_events_target_time",
    }.issubset(_index_names())

    state.init_db()

    after = _index_names()
    assert "idx_analytics_events_actor_time" not in after
    assert "idx_analytics_events_target_time" not in after
    assert "idx_analytics_usage_user_time" in after


def test_init_schema_migrates_legacy_llm_usage_table_adding_call_kind(tmp_path, monkeypatch):
    from berangaria.core import state

    db_path = str(tmp_path / "legacy_analytics.db")
    monkeypatch.setattr(state, "DB_PATH", db_path)
    monkeypatch.setattr(store, "_schema_db_path", None)

    state._db_execute(
        "CREATE TABLE analytics_llm_usage ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "occurred_at REAL NOT NULL, "
        "chat_id INTEGER NOT NULL, "
        "chat_type TEXT NOT NULL, "
        "user_id INTEGER NOT NULL, "
        "user_name TEXT NOT NULL, "
        "provider TEXT NOT NULL, "
        "model TEXT NOT NULL, "
        "prompt_tokens INTEGER NOT NULL, "
        "cached_tokens INTEGER NOT NULL, "
        "cache_write_tokens INTEGER NOT NULL, "
        "completion_tokens INTEGER NOT NULL, "
        "total_tokens INTEGER NOT NULL, "
        "cost_microusd INTEGER NOT NULL)"
    )
    state._db_execute(
        "INSERT INTO analytics_llm_usage "
        "(occurred_at, chat_id, chat_type, user_id, user_name, provider, model, "
        "prompt_tokens, cached_tokens, cache_write_tokens, completion_tokens, "
        "total_tokens, cost_microusd) "
        "VALUES (1800000000.0, 42, 'private', 42, 'Аня', 'deepseek', 'deepseek-flash', "
        "1000, 600, 0, 100, 1100, 500)"
    )

    store.init_schema()

    cols = {
        str(col[1])
        for col in (
            state._db_execute("PRAGMA table_info(analytics_llm_usage)", fetch=True) or []
        )
    }
    assert "call_kind" in cols

    assert store.record_llm_usage(
        chat_id=42,
        chat_type="private",
        user_id=42,
        user_name="Суммаризация",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=2000,
        cached_tokens=1000,
        cache_write_tokens=0,
        completion_tokens=200,
        total_tokens=2200,
        cost_usd=0.0003,
        call_kind="summary",
        occurred_at=1_800_000_010.0,
    )

    overview = store.get_overview("all", chat_id=42)
    assert overview["requests"] == 2
    assert overview["cost_microusd"] == 800
    assert overview["summary_calls"] == 1
    assert overview["summary_cost_microusd"] == 300
    assert overview["summary_cost_usd"] == 0.0003

    top_chats = store.get_top_chats()
    assert len(top_chats) == 1
    assert top_chats[0]["chat_calls"] == 1
    assert top_chats[0]["summary_calls"] == 1
    assert top_chats[0]["user_name"] == "Аня"


def test_overview_leaderboards_and_top_chats_split_chat_and_summary_calls(isolated_db):
    base = 1_800_000_000.0
    # Old call outside `since` window.
    store.record_llm_usage(
        chat_id=-999,
        chat_type="supergroup",
        user_id=5,
        user_name="Старый",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=500,
        cached_tokens=0,
        cache_write_tokens=0,
        completion_tokens=50,
        total_tokens=550,
        cost_usd=0.05,
        occurred_at=base - 10_000,
    )
    # Active group: 2 chat calls + 1 summary call.
    store.record_llm_usage(
        chat_id=-100,
        chat_type="supergroup",
        user_id=1,
        user_name="Аня",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=1000,
        cached_tokens=800,
        cache_write_tokens=0,
        completion_tokens=100,
        total_tokens=1100,
        cost_usd=0.002,
        occurred_at=base + 10,
    )
    store.record_llm_usage(
        chat_id=-100,
        chat_type="supergroup",
        user_id=2,
        user_name="Борис",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=1000,
        cached_tokens=600,
        cache_write_tokens=0,
        completion_tokens=100,
        total_tokens=1100,
        cost_usd=0.001,
        occurred_at=base + 20,
    )
    store.record_llm_usage(
        chat_id=-100,
        chat_type="group",
        user_id=0,
        user_name="Суммаризация",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=2000,
        cached_tokens=1000,
        cache_write_tokens=0,
        completion_tokens=300,
        total_tokens=2300,
        cost_usd=0.0015,
        call_kind="summary",
        occurred_at=base + 30,
    )
    # Private chat: lower cost than group -100.
    store.record_llm_usage(
        chat_id=42,
        chat_type="private",
        user_id=42,
        user_name="Миша",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=500,
        cached_tokens=250,
        cache_write_tokens=0,
        completion_tokens=50,
        total_tokens=550,
        cost_usd=0.0005,
        occurred_at=base + 40,
    )

    overview = store.get_overview("all", chat_id=-100)
    assert overview["requests"] == 3
    assert overview["cost_microusd"] == 4500
    assert overview["summary_calls"] == 1
    assert overview["summary_cost_microusd"] == 1500
    assert overview["summary_cost_usd"] == 0.0015

    # Summary calls must not pollute the per-user cost leaderboard.
    leaders = store.get_leaderboards("all", chat_id=-100)
    assert [(row["user_id"], row["value"]) for row in leaders["cost"]] == [
        (1, 2000),
        (2, 1000),
    ]

    chats = store.get_top_chats(since=base, limit=8)
    assert [c["chat_id"] for c in chats] == [-100, 42]
    group_row = chats[0]
    assert group_row["calls"] == 3
    assert group_row["chat_calls"] == 2
    assert group_row["summary_calls"] == 1
    assert group_row["total_tokens"] == 4500
    assert group_row["cost_microusd"] == 4500
    assert group_row["cost_usd"] == 0.0045
    assert group_row["cache_hit_rate"] == 2400 / 4000

    private_row = chats[1]
    assert private_row["chat_type"] == "private"
    assert private_row["user_name"] == "Миша"
    assert private_row["calls"] == 1
    assert private_row["chat_calls"] == 1
    assert private_row["summary_calls"] == 0
    assert private_row["cache_hit_rate"] == 0.5

    limited = store.get_top_chats(since=base, limit=1)
    assert len(limited) == 1
    assert limited[0]["chat_id"] == -100
