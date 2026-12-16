import asyncio
import time
from datetime import UTC, datetime
from types import SimpleNamespace

from berangaria.analytics import store as analytics_store
from berangaria.chat import analytics_ui, health, media_handlers
from berangaria.core import polling_diagnostics, state
from berangaria.memory import store as memory_store


class _FakeQdrantClient:
    def __init__(self, counts: dict[str, int]):
        self._counts = dict(counts)
        self.calls: list[tuple[str, str]] = []

    def collection_exists(self, collection_name: str) -> bool:
        self.calls.append(("exists", collection_name))
        return collection_name in self._counts

    def count(self, collection_name: str, exact: bool = True):
        self.calls.append(("count", collection_name))
        return SimpleNamespace(count=self._counts[collection_name])


def test_collect_health_snapshot_full_healthy_and_renders_cleanly(
    isolated_db, tmp_path, monkeypatch
):
    analytics_store.init_schema()
    analytics_store.record_llm_usage(
        chat_id=42,
        chat_type="private",
        user_id=42,
        user_name="Owner",
        provider="deepseek",
        model="deepseek-flash",
        prompt_tokens=1000,
        cached_tokens=800,
        cache_write_tokens=0,
        completion_tokens=120,
        total_tokens=1120,
        cost_usd=0.001,
    )
    # Seed 1 learned sticker and 2 approved memory facts + 1 pending queue source.
    assert state.upsert_learned_sticker(
        {
            "file_id": "fid_1",
            "file_unique_id": "uid_1",
            "filename": "tg_uid_1.webp",
            "emotion": "радость",
        },
        added_by=42,
    )
    src_id = state.insert_memory_source(
        scope="private_42",
        author_id="42",
        author_name="Owner",
        message_id=10,
        text="Люблю кофе",
        created_at=time.time(),
        status="waiting",
    )
    state.commit_memory_facts(
        [
            state.MemoryFactWrite(
                scope="private_42",
                subject_id="42",
                fact_key="drink",
                fact="Любит кофе",
                source_id=src_id,
                source_quote="Люблю кофе",
                source_message_id=10,
                source_created_at=time.time(),
                mem0_id="m1",
            ),
            state.MemoryFactWrite(
                scope="private_42",
                subject_id="42",
                fact_key="pet",
                fact="Есть кот",
                source_id=src_id,
                source_quote="Есть кот",
                source_message_id=11,
                source_created_at=time.time(),
                mem0_id="m2",
            ),
        ]
    )
    state.insert_memory_source(
        scope="private_42",
        author_id="42",
        author_name="Owner",
        message_id=12,
        text="Ещё факт",
        created_at=time.time(),
        status="pending",
    )

    # Create real heartbeat and log files.
    hb_path = tmp_path / "loop_heartbeat"
    hb_path.write_text("123.456\n", encoding="utf-8")
    log_path = tmp_path / "bot.log"
    log_path.write_bytes(b"x" * 2048)

    monkeypatch.setattr(polling_diagnostics, "LOOP_HEARTBEAT_PATH", hb_path)
    monkeypatch.setattr(health.config, "LOG_FILE", log_path)
    monkeypatch.setattr(health.config, "CHAT_PROVIDER", "deepseek")
    monkeypatch.setattr(health.config, "MODEL", "deepseek-flash")
    monkeypatch.setattr(health.config, "STICKER_INDEX_VERSION", 3)
    monkeypatch.setattr(health.config, "QDRANT_PATH", "")
    monkeypatch.setattr(
        polling_diagnostics,
        "snapshot",
        lambda: SimpleNamespace(
            uptime_seconds=3600.0,
            seconds_since_poll=5.0,
            polls_seen=420,
            seconds_since_update=60.0,
            last_error_type=None,
            last_error_at=None,
        ),
    )

    fake_qdrant = _FakeQdrantClient({"stickers": 315, "mem0": 2})
    monkeypatch.setattr(health.stickers_store, "get_client", lambda: fake_qdrant)
    monkeypatch.setattr(health.stickers_store, "get_applied_version", lambda: 3)
    monkeypatch.setattr(
        memory_store,
        "memory",
        SimpleNamespace(vector_store=SimpleNamespace(client=fake_qdrant)),
    )

    state.histories["private_42"] = [{"role": "user", "content": "hi"}]
    state.cache_media_image("img_1", "ZmFrZQ==", "image/jpeg")
    state.cache_media_description("desc_1", "Кот на диване")
    state.message_buffer["42_42"] = {"messages": []}
    monkeypatch.setitem(media_handlers.album_buffer, "42_42_grp", {"items": []})

    next_run = datetime(2027, 1, 1, 5, 0, tzinfo=UTC)
    snap = asyncio.run(health.collect_health_snapshot(next_summary_run=lambda: next_run))

    # Verify all required top-level and nested keys.
    assert snap["polling"]["uptime_seconds"] == 3600.0
    assert snap["polling"]["seconds_since_poll"] == 5.0
    assert snap["polling"]["polls_seen"] == 420
    assert snap["polling"]["seconds_since_update"] == 60.0
    assert snap["polling"]["heartbeat_age_seconds"] is not None
    assert snap["polling"]["heartbeat_age_seconds"] >= 0.0
    assert snap["polling"]["last_error_type"] is None
    assert snap["polling"]["last_error_age_seconds"] is None

    assert snap["llm"] == {
        "provider": "deepseek",
        "model": "deepseek-flash",
        "cache_hit_rate_24h": 0.8,
    }

    mem = snap["memory"]
    assert mem["mem0_initialized"] is True
    assert mem["qdrant_status"] == "ok"
    assert mem["qdrant_latency_ms"] >= 0.0
    assert mem["sticker_count"] == 315
    assert mem["learned_stickers_count"] == 1
    assert mem["sticker_applied_version"] == 3
    assert mem["sticker_target_version"] == 3
    assert mem["mem0_facts_count"] == 2
    assert mem["sqlite_facts_count"] == 2
    assert mem["facts_drift"] == 0
    assert mem["queue"] == {
        "waiting": 1,
        "pending": 1,
        "processing": 0,
        "dead": 0,
        "needs_reconcile": 0,
    }

    assert snap["caches"] == {
        "histories": 1,
        "media_image_cache": 1,
        "media_image_cache_max": state.MEDIA_IMAGE_CACHE_MAX,
        "media_description_cache": 1,
        "media_description_cache_max": state.MEDIA_CACHE_MAX,
        "message_buffer": 1,
        "album_buffer": 1,
    }

    assert snap["storage"]["db_size_bytes"] > 0
    assert snap["storage"]["log_size_bytes"] == 2048
    assert snap["summary"]["next_run_at"] is not None
    assert snap["summary"]["next_run_in_seconds"] is not None

    # End-to-end compatibility with analytics_ui.render_health_report.
    rendered = analytics_ui.render_health_report(snap)
    assert "Polling: 🟢 OK" in rendered
    assert "deepseek-flash (deepseek)" in rendered
    assert "кэш prompt (24ч): 80%" in rendered
    assert "Mem0: 🟢 готов · Qdrant: 🟢 ok" in rendered
    assert "факты: Mem0 2 / SQLite 2 (совпадают)" in rendered
    assert "стикеры: 315 · индекс v3/v3 (🟢)" in rendered
    assert "wait 1 / pend 1 / proc 0 / dead 0 / rec 0" in rendered
    assert "буферы: 2 (msg 1, alb 1)" in rendered
    assert "2.0 КБ" in rendered


def test_collect_health_snapshot_handles_qdrant_timeout(isolated_db, monkeypatch):
    monkeypatch.setattr(health, "QDRANT_PROBE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(health.stickers_store, "get_applied_version", lambda: 2)
    monkeypatch.setattr(health.config, "STICKER_INDEX_VERSION", 3)

    def slow_probe():
        time.sleep(0.25)
        return 100, 10

    monkeypatch.setattr(health, "_probe_qdrant", slow_probe)
    monkeypatch.setattr(analytics_store, "get_overview", lambda period="24h": {})

    snap = asyncio.run(health.collect_health_snapshot())

    assert snap["memory"]["qdrant_status"] == "timeout"
    assert snap["memory"]["qdrant_latency_ms"] >= 30.0
    assert snap["memory"]["sticker_count"] is None
    assert snap["memory"]["mem0_facts_count"] is None
    assert snap["memory"]["facts_drift"] is None
    # Non-Qdrant fields still collected cleanly.
    assert snap["memory"]["sticker_applied_version"] == 2
    assert snap["memory"]["sticker_target_version"] == 3
    assert snap["llm"]["cache_hit_rate_24h"] is None

    rendered = analytics_ui.render_health_report(snap)
    assert "Qdrant: 🔴 timeout" in rendered
    assert "v2/v3 (⚠️ устарел)" in rendered
    assert "кэш prompt (24ч): н/д" in rendered


def test_collect_health_snapshot_handles_qdrant_error_and_missing_files(
    isolated_db, tmp_path, monkeypatch
):
    def broken_count():
        raise ConnectionError("connection refused")

    monkeypatch.setattr(health.stickers_store, "collection_count", broken_count)
    monkeypatch.setattr(health.stickers_store, "get_applied_version", lambda: 3)
    monkeypatch.setattr(polling_diagnostics, "LOOP_HEARTBEAT_PATH", tmp_path / "missing_hb")
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "missing.db"))
    monkeypatch.setattr(health.config, "LOG_FILE", tmp_path / "missing.log")
    monkeypatch.setattr(memory_store, "memory", None)
    monkeypatch.setattr(
        analytics_store,
        "get_overview",
        lambda period="24h": (_ for _ in ()).throw(RuntimeError("db down")),
    )
    monkeypatch.setattr(
        polling_diagnostics,
        "snapshot",
        lambda: SimpleNamespace(
            uptime_seconds=600.0,
            seconds_since_poll=10.0,
            polls_seen=12,
            seconds_since_update=None,
            last_error_type="TimedOut",
            last_error_at=time.time() - 30.0,
        ),
    )

    snap = asyncio.run(
        health.collect_health_snapshot(
            next_summary_run=lambda: (_ for _ in ()).throw(RuntimeError("clock error"))
        )
    )

    assert snap["memory"]["mem0_initialized"] is False
    assert snap["memory"]["qdrant_status"] == "error"
    assert snap["memory"]["sticker_count"] is None
    assert snap["memory"]["mem0_facts_count"] is None
    assert snap["polling"]["heartbeat_age_seconds"] is None
    assert snap["polling"]["last_error_type"] == "TimedOut"
    assert snap["polling"]["last_error_age_seconds"] >= 29.0
    assert snap["storage"] == {"db_size_bytes": None, "log_size_bytes": None}
    assert snap["summary"] == {"next_run_at": None, "next_run_in_seconds": None}

    rendered = analytics_ui.render_health_report(snap)
    assert "Qdrant: 🔴 error" in rendered
    assert "Mem0: 🔴 не готов" in rendered
    assert "ошибка: TimedOut" in rendered
    assert "БД: н/д · лог: н/д" in rendered


def test_collect_health_snapshot_mem0_drift_and_local_qdrant_lock_safety(
    isolated_db, tmp_path, monkeypatch
):
    # Insert 1 SQLite fact while Qdrant reports 3 Mem0 points -> drift = +2.
    src_id = state.insert_memory_source(
        scope="private_42",
        author_id="42",
        author_name="Owner",
        message_id=1,
        text="Факт",
        created_at=time.time(),
        status="pending",
    )
    state.commit_memory_facts(
        [
            state.MemoryFactWrite(
                scope="private_42",
                subject_id="42",
                fact_key="k1",
                fact="v1",
                source_id=src_id,
                source_quote="Факт",
                source_message_id=1,
                source_created_at=time.time(),
                mem0_id="m1",
            )
        ]
    )

    fake_server_client = _FakeQdrantClient({"stickers": 50, "mem0": 3})
    monkeypatch.setattr(health.config, "QDRANT_PATH", "")
    monkeypatch.setattr(health.stickers_store, "get_client", lambda: fake_server_client)
    monkeypatch.setattr(memory_store, "memory", None)

    snap_drift = asyncio.run(health.collect_health_snapshot())
    assert snap_drift["memory"]["mem0_initialized"] is False
    assert snap_drift["memory"]["mem0_facts_count"] == 3
    assert snap_drift["memory"]["sqlite_facts_count"] == 1
    assert snap_drift["memory"]["facts_drift"] == 2
    assert "⚠️ рассинхрон" in analytics_ui.render_health_report(snap_drift)

    # Local QDRANT_PATH mode with memory_store.memory=None must not open a second
    # local Qdrant client on QDRANT_PATH/mem0 (avoids exclusive file-lock errors).
    monkeypatch.setattr(health.config, "QDRANT_PATH", str(tmp_path / "local_qdrant"))
    monkeypatch.setattr(health.stickers_store, "collection_count", lambda: 50)

    def forbid_client():
        raise AssertionError("must not call get_client() for mem0 in local QDRANT_PATH mode")

    monkeypatch.setattr(health.stickers_store, "get_client", forbid_client)
    snap_local = asyncio.run(health.collect_health_snapshot())
    assert snap_local["memory"]["qdrant_status"] == "ok"
    assert snap_local["memory"]["sticker_count"] == 50
    assert snap_local["memory"]["mem0_facts_count"] is None
    assert snap_local["memory"]["facts_drift"] is None

    # Once memory_store.memory is initialized dynamically, local mode reuses its client.
    local_mem0_client = _FakeQdrantClient({"mem0": 1})
    monkeypatch.setattr(
        memory_store,
        "memory",
        SimpleNamespace(vector_store=SimpleNamespace(client=local_mem0_client)),
    )
    snap_local_ready = asyncio.run(health.collect_health_snapshot())
    assert snap_local_ready["memory"]["mem0_initialized"] is True
    assert snap_local_ready["memory"]["mem0_facts_count"] == 1
    assert snap_local_ready["memory"]["facts_drift"] == 0
