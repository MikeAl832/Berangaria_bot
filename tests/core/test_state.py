import asyncio
import sqlite3
import time

import pytest

from berangaria.core import state


@pytest.fixture(autouse=True)
def _reset_runtime_settings_between_tests():
    state.reset_runtime_settings()
    yield
    state.reset_runtime_settings()


def test_media_cache_roundtrip():
    state.media_description_cache.clear()
    assert state.get_cached_media_description("unknown") is None

    state.cache_media_description("abc", "описание картинки")
    assert state.get_cached_media_description("abc") == "описание картинки"


def test_media_cache_ignores_empty():
    state.media_description_cache.clear()
    state.cache_media_description("", "desc")          # пустой ключ
    state.cache_media_description("id", "")            # пустое описание
    assert state.get_cached_media_description("") is None
    assert state.get_cached_media_description("id") is None


def test_media_cache_lru_eviction(monkeypatch):
    state.media_description_cache.clear()
    monkeypatch.setattr(state, "MEDIA_CACHE_MAX", 3)

    for i in range(3):
        state.cache_media_description(f"id{i}", f"d{i}")

    # Освежаем id0 — теперь самый старый id1
    assert state.get_cached_media_description("id0") == "d0"

    state.cache_media_description("id3", "d3")  # переполнение -> вытесняется id1

    assert state.get_cached_media_description("id1") is None
    assert state.get_cached_media_description("id0") == "d0"
    assert state.get_cached_media_description("id3") == "d3"
    assert len(state.media_description_cache) == 3


def test_history_persistence_roundtrip(monkeypatch, tmp_path):
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(state, "DB_PATH", str(db_file))

    state.histories.clear()
    state.init_db()

    state.histories["private_42"] = [
        {"role": "user", "content": "привет"},
        {"role": "assistant", "content": "и тебе"},
    ]
    state.save_history("private_42")

    # Эмулируем рестарт: память чистая, грузим с диска
    state.histories.clear()
    loaded = state.load_all_histories()

    assert loaded == 1
    assert state.histories["private_42"][0]["content"] == "привет"
    assert state.histories["private_42"][1]["content"] == "и тебе"


def test_init_db_fails_fast_when_schema_cannot_be_created(monkeypatch):
    def fail_execute(*args, **kwargs):
        raise OSError("disk is read-only")

    monkeypatch.setattr(state, "_db_execute", fail_execute)

    with pytest.raises(OSError, match="read-only"):
        state.init_db()


def test_history_delete(monkeypatch, tmp_path):
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(state, "DB_PATH", str(db_file))

    state.histories.clear()
    state.init_db()
    state.histories["group_1"] = [{"role": "user", "content": "x"}]
    state.save_history("group_1")

    state.delete_history("group_1")
    state.histories.clear()
    assert state.load_all_histories() == 0


def test_runtime_settings_use_config_default_when_empty(monkeypatch, tmp_path):
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(state, "DB_PATH", str(db_file))
    monkeypatch.setattr(state, "random_reply_chance", 10)

    state.init_db()
    settings = state.load_runtime_settings(default_random_reply_chance=17)

    assert settings.random_reply_chance == 17
    assert state.random_reply_chance == 17


def test_random_reply_chance_persists_between_restarts(monkeypatch, tmp_path):
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(state, "DB_PATH", str(db_file))
    monkeypatch.setattr(state, "random_reply_chance", 10)

    state.init_db()
    assert state.set_random_reply_chance(42) == 42

    # Эмулируем рестарт: in-memory значение потеряно, БД осталась.
    state.random_reply_chance = 10
    settings = state.load_runtime_settings(default_random_reply_chance=10)

    assert settings.random_reply_chance == 42
    assert state.random_reply_chance == 42


@pytest.mark.parametrize("value", [-1, 101, True, "10"])
def test_random_reply_chance_validation_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        state.validate_random_reply_chance(value)


def test_sticker_description_persists_across_ram_clear(monkeypatch, tmp_path):
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(state, "DB_PATH", str(db_file))
    state.media_description_cache.clear()
    state.init_db()

    state.cache_sticker_description("stk-uniq-1", "кот в очках с надписью круто", emoji="😎")
    assert state.get_sticker_description("stk-uniq-1") == "кот в очках с надписью круто"

    # Emulate process restart: RAM cache is empty, SQLite still holds the sticker description.
    state.media_description_cache.clear()
    assert state.get_cached_media_description("stk-uniq-1") is None
    assert state.get_sticker_description("stk-uniq-1") == "кот в очках с надписью круто"
    assert state.get_cached_media_description("stk-uniq-1") == "кот в очках с надписью круто"


def test_cleanup_old_chats_deletes_stale_chat_and_group_state_without_popping_locks(
    monkeypatch, tmp_path
):
    """H13: cleans stale group state + SQLite and preserves lock instances."""
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "cleanup.db"))
    state.init_db()

    stale_time = time.time() - 80 * 3600
    fresh_time = time.time() - 60

    state.histories["group_-100"] = [{"role": "user", "content": "старое"}]
    state.chat_tokens["group_-100"] = 123
    state.api_call_count["group_-100"] = 4
    state.last_activity["group_-100"] = stale_time
    state.random_reply_cooldown[-100] = 10.0
    state.group_activity_versions[-100] = 7
    state.bot_presence_started_at[-100] = 5.0
    state.save_history("group_-100")

    state.histories["private_42"] = [{"role": "user", "content": "свежее"}]
    state.last_activity["private_42"] = fresh_time
    state.save_history("private_42")

    turn_lock = state.get_turn_lock("group_-100")
    history_lock = state.get_history_lock("group_-100")

    removed = asyncio.run(state.cleanup_old_chats(max_age_hours=72))

    assert removed == 1
    assert "group_-100" not in state.histories
    assert "group_-100" not in state.chat_tokens
    assert "group_-100" not in state.api_call_count
    assert "group_-100" not in state.last_activity
    assert -100 not in state.random_reply_cooldown
    assert -100 not in state.group_activity_versions
    assert -100 not in state.bot_presence_started_at
    # Объекты блокировок остаются на месте — split-lock гонка исключена.
    assert state.get_turn_lock("group_-100") is turn_lock
    assert state.get_history_lock("group_-100") is history_lock
    assert "private_42" in state.histories

    # Подтверждаем удаление в SQLite.
    state.histories.clear()
    assert state.load_all_histories() == 1
    assert "private_42" in state.histories
    assert "group_-100" not in state.histories


def test_cleanup_old_chats_preserves_ram_when_sqlite_delete_fails(
    monkeypatch, tmp_path
):
    """H13: RAM must not be mutated if delete_history() returns False."""
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "cleanup_fail.db"))
    state.init_db()

    stale_time = time.time() - 80 * 3600
    state.histories["group_-200"] = [{"role": "user", "content": "x"}]
    state.chat_tokens["group_-200"] = 50
    state.api_call_count["group_-200"] = 2
    state.last_activity["group_-200"] = stale_time
    state.random_reply_cooldown[-200] = 1.0
    state.group_activity_versions[-200] = 3
    state.bot_presence_started_at[-200] = 2.0
    state.save_history("group_-200")

    def failing_delete(key: str) -> bool:
        # До возврата из delete_history RAM ещё обязана быть нетронутой.
        assert key in state.histories
        assert key in state.last_activity
        return False

    monkeypatch.setattr(state, "delete_history", failing_delete)

    removed = asyncio.run(state.cleanup_old_chats(max_age_hours=72))

    assert removed == 0
    assert "group_-200" in state.histories
    assert "group_-200" in state.chat_tokens
    assert "group_-200" in state.api_call_count
    assert "group_-200" in state.last_activity
    assert -200 in state.random_reply_cooldown
    assert -200 in state.group_activity_versions
    assert -200 in state.bot_presence_started_at


def test_cleanup_old_chats_skips_locked_and_buffered_chats(monkeypatch, tmp_path):
    """H13: chats with active turns, held history locks, or pending buffers are skipped."""
    from berangaria.chat import media_handlers

    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "cleanup_busy.db"))
    state.init_db()

    stale_time = time.time() - 80 * 3600
    keys = [
        "group_-101",
        "group_-102",
        "group_-103",
        "private_55",
        "group_-104",
        "private_66",
        "group_-105",
    ]
    for key in keys:
        state.histories[key] = [{"role": "user", "content": key}]
        state.last_activity[key] = stale_time
        state.save_history(key)

    state.message_buffer["-103_42"] = {"messages": [{"text": "hi"}]}
    state.message_buffer["55_55"] = {"messages": [{"text": "hi"}]}
    monkeypatch.setitem(media_handlers.album_buffer, "-104_42_mg1", {"items": []})
    monkeypatch.setitem(media_handlers.album_buffer, "66_66_mg2", {"items": []})

    async def scenario():
        async with state.get_turn_lock("group_-101"), state.get_history_lock("group_-102"):
            return await state.cleanup_old_chats(max_age_hours=72)

    removed = asyncio.run(scenario())

    assert removed == 1
    assert "group_-105" not in state.histories
    for protected in keys[:-1]:
        assert protected in state.histories
        assert protected in state.last_activity


def test_cleanup_old_chats_enforces_lock_order_and_rechecks_activity(
    monkeypatch, tmp_path
):
    """H13: acquires turn_lock before history_lock and re-checks activity after acquire."""
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "cleanup_race.db"))
    state.init_db()

    stale_time = time.time() - 80 * 3600
    state.histories["private_77"] = [{"role": "user", "content": "old"}]
    state.last_activity["private_77"] = stale_time
    state.save_history("private_77")

    order: list[str] = []

    class TrackingTurnLock:
        def __init__(self):
            self._inner = asyncio.Lock()

        def locked(self):
            return self._inner.locked()

        async def __aenter__(self):
            await self._inner.acquire()
            order.append("turn")
            # Эмулируем приход активности прямо перед завершением захвата turn_lock.
            state.touch_activity("private_77")
            return self

        async def __aexit__(self, *args):
            self._inner.release()

    class TrackingHistoryLock:
        def __init__(self):
            self._inner = asyncio.Lock()

        def locked(self):
            return self._inner.locked()

        async def __aenter__(self):
            await self._inner.acquire()
            order.append("history")
            return self

        async def __aexit__(self, *args):
            self._inner.release()

    state._turn_locks["private_77"] = TrackingTurnLock()
    state._history_locks["private_77"] = TrackingHistoryLock()

    removed = asyncio.run(state.cleanup_old_chats(max_age_hours=72))

    assert removed == 0
    assert order == ["turn", "history"]
    assert "private_77" in state.histories
    state.histories.clear()
    assert state.load_all_histories() == 1
    assert "private_77" in state.histories


def test_learned_stickers_crud_and_latest_file_id(isolated_db):
    assert state.count_learned_stickers() == 0
    assert state.list_learned_stickers() == []

    first = {
        "file_unique_id": "uniq_1",
        "filename": "tg_uniq_1.webp",
        "file_id": "CAAC_v1",
        "set_name": "cats_pack",
        "emoji": "😎",
        "description": "кот в очках",
        "emotion": "крутость",
        "keywords": ["кот", "очки"],
        "text_on_sticker": "ок",
    }
    assert state.upsert_learned_sticker(first, added_by=42) is True
    assert state.count_learned_stickers() == 1

    listed = state.list_learned_stickers()
    assert len(listed) == 1
    assert listed[0]["file_unique_id"] == "uniq_1"
    assert listed[0]["filename"] == "tg_uniq_1.webp"
    assert listed[0]["file_id"] == "CAAC_v1"
    assert listed[0]["set_name"] == "cats_pack"
    assert listed[0]["emoji"] == "😎"
    assert listed[0]["description"] == "кот в очках"
    assert listed[0]["text_on_sticker"] == "ок"

    # Re-upsert updates file_id & description without duplicating or erasing added_by.
    updated = {
        **first,
        "file_id": "CAAC_v2",
        "description": "кот в солнцезащитных очках",
    }
    assert state.upsert_learned_sticker(updated, added_by=None) is True
    assert state.count_learned_stickers() == 1
    rows = state._db_execute(
        "SELECT added_by FROM learned_stickers WHERE file_unique_id = ?",
        ("uniq_1",),
        fetch=True,
    )
    assert rows == [(42,)]
    assert state.list_learned_stickers()[0]["file_id"] == "CAAC_v2"
    assert state.list_learned_stickers()[0]["description"] == "кот в солнцезащитных очках"

    # Row-level file_id always wins over stale record_json.
    state._db_execute(
        "UPDATE learned_stickers SET file_id = ? WHERE file_unique_id = ?",
        ("CAAC_v3_latest", "uniq_1"),
    )
    assert state.list_learned_stickers()[0]["file_id"] == "CAAC_v3_latest"

    # Omitting filename derives a deterministic tg_<file_unique_id>.webp name.
    assert state.upsert_learned_sticker(
        {"file_unique_id": "uniq_2", "file_id": "CAAC_other", "description": "собака"}
    ) is True
    assert state.count_learned_stickers() == 2
    by_uid = {item["file_unique_id"]: item for item in state.list_learned_stickers()}
    assert by_uid["uniq_2"]["filename"] == "tg_uniq_2.webp"

    assert state.delete_learned_sticker("uniq_1") is True
    assert state.delete_learned_sticker("uniq_1") is False
    assert state.delete_learned_sticker("") is False
    assert state.count_learned_stickers() == 1
    assert [item["file_unique_id"] for item in state.list_learned_stickers()] == ["uniq_2"]


def test_learned_stickers_rejects_invalid_and_skips_corrupt_json(isolated_db):
    assert state.upsert_learned_sticker({}) is False
    assert state.upsert_learned_sticker({"file_unique_id": "u1"}) is False
    assert state.upsert_learned_sticker({"file_id": "f1"}) is False
    assert state.upsert_learned_sticker("not-a-dict") is False  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        state.upsert_learned_sticker(
            {"file_unique_id": "u1", "file_id": "f1"},
            added_by=True,
        )

    assert state.upsert_learned_sticker(
        {"file_unique_id": "u1", "filename": "shared.webp", "file_id": "f1"}
    ) is True
    # Distinct file_unique_id colliding on UNIQUE filename fails cleanly.
    assert state.upsert_learned_sticker(
        {"file_unique_id": "u2", "filename": "shared.webp", "file_id": "f2"}
    ) is False
    assert state.count_learned_stickers() == 1

    # Corrupt JSON / non-object rows are skipped safely without breaking valid entries.
    now = time.time()
    state._db_execute(
        "INSERT INTO learned_stickers "
        "(file_unique_id, filename, file_id, set_name, emoji, record_json, added_by, created_at) "
        "VALUES (?, ?, ?, '', '', ?, NULL, ?)",
        ("corrupt_1", "corrupt_1.webp", "f_bad1", "{not valid json", now),
    )
    state._db_execute(
        "INSERT INTO learned_stickers "
        "(file_unique_id, filename, file_id, set_name, emoji, record_json, added_by, created_at) "
        "VALUES (?, ?, ?, '', '', ?, NULL, ?)",
        ("corrupt_2", "corrupt_2.webp", "f_bad2", "[1, 2, 3]", now),
    )
    listed = state.list_learned_stickers()
    assert [item["file_unique_id"] for item in listed] == ["u1"]


def test_dynamic_allowlist_persistence_and_reset_roundtrip(isolated_db):
    base_users = [100, 200]
    base_groups = [-10, -20]

    assert state.allow_user(300) is True
    assert state.deny_user(200, owner_id=100) is True
    assert state.allow_group(-30) is True
    assert state.deny_group(-20) is True

    assert state.get_effective_allowed_users(base_users, owner_id=100) == {100, 300}
    assert state.get_effective_allowed_groups(base_groups) == {-10, -30}

    overrides = state.get_allowlist_overrides()
    assert overrides == {
        "allowed_users_extra": [300],
        "allowed_users_revoked": [200],
        "allowed_groups_extra": [-30],
        "allowed_groups_revoked": [-20],
    }
    # Mutating returned lists must not corrupt in-memory state.
    overrides["allowed_users_extra"].append(999)
    assert 999 not in state.allowed_users_extra

    # Flipping a revoked user/group back to allowed moves it cleanly across sets.
    assert state.allow_user(200) is True
    assert state.deny_user(300, owner_id=100) is True
    assert state.allow_group(-20) is True
    assert state.deny_group(-30) is True
    assert state.get_effective_allowed_users(base_users, owner_id=100) == {100, 200}
    assert state.get_effective_allowed_groups(base_groups) == {-10, -20}

    # Simulate process restart: clear RAM and reload from SQLite.
    state.reset_runtime_settings()
    assert state.get_allowlist_overrides() == {
        "allowed_users_extra": [],
        "allowed_users_revoked": [],
        "allowed_groups_extra": [],
        "allowed_groups_revoked": [],
    }
    loaded = state.load_runtime_settings(default_random_reply_chance=15)
    assert loaded.random_reply_chance == 15
    assert loaded.allowed_users_extra == frozenset({200})
    assert loaded.allowed_users_revoked == frozenset({300})
    assert loaded.allowed_groups_extra == frozenset({-20})
    assert loaded.allowed_groups_revoked == frozenset({-30})
    assert state.get_effective_allowed_users(base_users, owner_id=100) == {100, 200}
    assert state.get_effective_allowed_groups(base_groups) == {-10, -20}


def test_owner_user_is_immutable_and_cannot_be_revoked(isolated_db):
    assert state.deny_user(100, owner_id=100) is False
    assert state.get_allowlist_overrides()["allowed_users_revoked"] == []
    assert state._load_runtime_setting(state.RuntimeSettingKey.ALLOWED_USERS_REVOKED) is None

    # Even if SQLite is tampered with directly, owner_id stays allowed.
    state._save_runtime_setting(state.RuntimeSettingKey.ALLOWED_USERS_REVOKED, [100, 200])
    state.load_runtime_settings(default_random_reply_chance=10)
    assert state.get_effective_allowed_users([200, 300], owner_id=100) == {100, 300}
    assert state.get_effective_allowed_users([], owner_id=100) == {100}

    for bad_id in (True, False, "100", None):
        with pytest.raises(ValueError):
            state.allow_user(bad_id)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            state.deny_user(bad_id, owner_id=100)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            state.allow_group(bad_id)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            state.deny_group(bad_id)  # type: ignore[arg-type]


def test_allowlist_write_through_preserves_ram_when_sqlite_fails(isolated_db, monkeypatch):
    assert state.allow_user(300) is True
    assert state.allow_group(-300) is True

    def fail_save(_items):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(state, "_save_runtime_settings", fail_save)

    assert state.allow_user(400) is False
    assert state.deny_user(300, owner_id=100) is False
    assert state.allow_group(-400) is False
    assert state.deny_group(-300) is False

    assert state.get_allowlist_overrides() == {
        "allowed_users_extra": [300],
        "allowed_users_revoked": [],
        "allowed_groups_extra": [-300],
        "allowed_groups_revoked": [],
    }


def test_load_runtime_settings_recovers_from_corrupt_allowlist_rows(isolated_db):
    state._save_runtime_setting(state.RuntimeSettingKey.ALLOWED_USERS_EXTRA, [42])
    state._db_execute(
        "INSERT INTO runtime_settings(key, value, updated_at) VALUES(?, ?, ?)",
        (state.RuntimeSettingKey.ALLOWED_USERS_REVOKED.value, "{broken-json", time.time()),
    )
    state._save_runtime_setting(state.RuntimeSettingKey.ALLOWED_GROUPS_EXTRA, [True, -10])
    state._save_runtime_setting(state.RuntimeSettingKey.ALLOWED_GROUPS_REVOKED, "not-a-list")

    loaded = state.load_runtime_settings(default_random_reply_chance=10)
    assert loaded.allowed_users_extra == frozenset({42})
    assert loaded.allowed_users_revoked == frozenset()
    assert loaded.allowed_groups_extra == frozenset()
    assert loaded.allowed_groups_revoked == frozenset()


def test_memory_queue_summary_counts_all_statuses_and_facts(isolated_db):
    assert state.get_memory_queue_summary() == {
        "waiting": 0,
        "pending": 0,
        "processing": 0,
        "dead": 0,
        "needs_reconcile": 0,
        "total_facts": 0,
    }

    now = time.time()
    # 1 waiting
    state.insert_memory_source(
        scope="private_1", author_id="1", author_name="A",
        message_id=1, created_at=now, text="msg waiting", status="waiting",
    )
    # 1 plain pending
    state.insert_memory_source(
        scope="private_2", author_id="2", author_name="B",
        message_id=2, created_at=now, text="msg pending", status="pending",
    )
    # 1 pending with needs_reconcile=1
    rec_id = state.insert_memory_source(
        scope="private_3", author_id="3", author_name="C",
        message_id=3, created_at=now, text="msg reconcile", status="pending",
    )
    state.fail_memory_source(
        rec_id, "partial mem0", allow_dead_letter=False, needs_reconcile=True, retry_delay_seconds=60.0
    )
    # 1 processing (claimed on a separate scope so backoff doesn't interfere)
    proc_id = state.insert_memory_source(
        scope="private_4", author_id="4", author_name="D",
        message_id=4, created_at=now, text="msg proc", status="pending",
    )
    claimed = state.claim_memory_sources(10, exclude_scopes={"private_2", "private_3"})
    assert [row.id for row in claimed] == [proc_id]

    # 1 dead
    dead_id = state.insert_memory_source(
        scope="private_5", author_id="5", author_name="E",
        message_id=5, created_at=now, text="msg dead", status="pending",
    )
    state._db_execute(
        "UPDATE memory_sources SET attempts=? WHERE id=?",
        (state.MEMORY_SOURCE_MAX_ATTEMPTS, dead_id),
    )
    assert state.fail_memory_source(dead_id, "terminal error") is True

    # 1 completed with 2 approved facts
    done_id = state.insert_memory_source(
        scope="private_6", author_id="6", author_name="F",
        message_id=6, created_at=now, text="msg done", status="pending",
    )
    state.commit_memory_facts(
        [
            state.MemoryFactWrite(
                scope="private_6", subject_id="6", fact_key="city",
                fact="Живёт в Москве", source_id=done_id, source_quote="в Москве",
                source_message_id=6, source_created_at=now, mem0_id="m1",
            ),
            state.MemoryFactWrite(
                scope="private_6", subject_id="6", fact_key="pet",
                fact="Есть кот", source_id=done_id, source_quote="кот",
                source_message_id=6, source_created_at=now, mem0_id="m2",
            ),
        ],
        complete_source_id=done_id,
    )

    # 1 abandoned (stale needs_reconcile must not count as active reconcile)
    ab_id = state.insert_memory_source(
        scope="private_7", author_id="7", author_name="G",
        message_id=7, created_at=now, text="msg abandoned", status="pending",
    )
    state._db_execute("UPDATE memory_sources SET needs_reconcile=1 WHERE id=?", (ab_id,))
    assert state.abandon_memory_source_by_message(scope="private_7", message_id=7) is True

    assert state.get_memory_queue_summary() == {
        "waiting": 1,
        "pending": 2,
        "processing": 1,
        "dead": 1,
        "needs_reconcile": 1,
        "total_facts": 2,
    }

    # Even with zero memory_sources rows, total_facts is still reported accurately.
    state._db_execute("DELETE FROM memory_sources")
    assert state.get_memory_queue_summary() == {
        "waiting": 0,
        "pending": 0,
        "processing": 0,
        "dead": 0,
        "needs_reconcile": 0,
        "total_facts": 2,
    }
