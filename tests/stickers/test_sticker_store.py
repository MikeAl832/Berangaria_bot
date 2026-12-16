"""Catalogue load + embed-text formula for the v3 sticker pack."""
import json
from pathlib import Path

import pytest

from berangaria.stickers import store as sticker_store
from berangaria.stickers.store import load_sticker_records, sticker_text


def test_load_sticker_records_json_array(tmp_path):
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps(
            [
                {"filename": "a", "emotion": "радость", "description": "улыбка"},
                {"filename": "b", "emotion": "грусть"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rows = load_sticker_records(path)
    assert len(rows) == 2
    assert rows[0]["filename"] == "a"


def test_load_sticker_records_jsonl(tmp_path):
    path = tmp_path / "pack.jsonl"
    path.write_text(
        '{"filename": "x", "emotion": "шок"}\n'
        '{"filename": "y", "emotion": "ирония"}\n',
        encoding="utf-8",
    )
    rows = load_sticker_records(path)
    assert [r["filename"] for r in rows] == ["x", "y"]


def test_sticker_text_prefers_occasion_fields_over_visual_only():
    text = sticker_text(
        {
            "emotion": "отказ",
            "secondary_emotions": ["ирония", "сомнение"],
            "action": "машет рукой",
            "use_cases": ["вежливый отказ", "не хочу"],
            "situation": "Когда твердо отказываешься от предложения.",
            "keywords": ["отказ", "ладонь"],
            "character": "Omar Sy",
            "franchise": "meme",  # noise — must not appear
            "description": "Мужчина поднял ладонь.",
            "text_on_sticker": "1+1",
        }
    )
    assert "отказ" in text
    assert "ирония" in text
    assert "вежливый отказ" in text
    assert "не хочу" in text
    assert "твердо отказываешься" in text
    assert "Omar Sy" in text
    assert "meme" not in text
    assert "текст: 1+1" in text
    # Occasion-ish content should appear before the pure visual line.
    assert text.index("вежливый отказ") < text.index("Мужчина поднял ладонь")


def test_repo_catalogue_loads_if_present():
    path = Path("data/stickers_clean.json")
    if not path.is_file():
        return
    rows = load_sticker_records(path)
    assert len(rows) >= 100
    assert all(r.get("filename") for r in rows)
    sample = sticker_text(rows[0])
    assert rows[0].get("emotion", "") in sample or "emotion" not in rows[0]


def test_removed_load_jsonl_alias():
    assert not hasattr(sticker_store, "load_jsonl")


def test_embed_texts_falls_back_on_batch_length_mismatch(monkeypatch):
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    single_calls = []

    def fake_post(url, headers, body, timeout=60.0, max_retries=8):
        if url.endswith(":batchEmbedContents"):
            return {"embeddings": [{"values": [3.0, 4.0]}]}
        text = body["content"]["parts"][0]["text"]
        single_calls.append(text)
        return {"embedding": {"values": [3.0, 4.0]}}

    monkeypatch.setattr(sticker_store, "_post_embed", fake_post)

    vecs = sticker_store.embed_texts(["one", "two"], batch_size=2)

    assert single_calls == ["one", "two"]
    assert len(vecs) == 2
    assert vecs[0] == pytest.approx([0.6, 0.8])
    assert vecs[1] == pytest.approx([0.6, 0.8])


def test_upsert_stickers_raises_on_embedding_count_mismatch(monkeypatch):
    upserts = []

    class _FakeClient:
        def collection_exists(self, name):
            return True

        def upsert(self, **kwargs):
            upserts.append(kwargs)

    monkeypatch.setattr(sticker_store, "embed_texts", lambda *a, **kw: [[1.0, 0.0]])

    records = [
        {"filename": "id-1", "emotion": "радость"},
        {"filename": "id-2", "emotion": "грусть"},
    ]
    with pytest.raises(ValueError, match="returned 1 vectors for 2 stickers"):
        sticker_store.upsert_stickers(records, client=_FakeClient(), batch_size=10)

    assert upserts == []


def test_embed_texts_single_item_uses_embed_content_directly(monkeypatch):
    """M25: single-text embed must hit :embedContent once, never :batchEmbedContents."""
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    calls = []

    def fake_post(url, headers, body, timeout=60.0, max_retries=8):
        calls.append({"url": url, "timeout": timeout, "max_retries": max_retries})
        return {"embedding": {"values": [3.0, 4.0]}}

    monkeypatch.setattr(sticker_store, "_post_embed", fake_post)

    vecs = sticker_store.embed_texts(
        ["ирония, ухмылка"], task_type="RETRIEVAL_QUERY", timeout=10.0, max_retries=1
    )

    assert len(calls) == 1
    assert calls[0]["url"].endswith(":embedContent")
    assert calls[0]["timeout"] == 10.0
    assert calls[0]["max_retries"] == 1
    assert vecs == [pytest.approx([0.6, 0.8])]


def test_search_stickers_single_request_no_double_timeout_on_error(monkeypatch):
    """M25: search_stickers failure must not trigger a second 10s fallback request."""
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    urls = []

    class _Point:
        def __init__(self, score, payload):
            self.score = score
            self.payload = payload

    class _QueryRes:
        def __init__(self, points):
            self.points = points

    class _FakeClient:
        def collection_exists(self, name):
            return True

        def query_points(self, **kwargs):
            return _QueryRes([
                _Point(0.9, {"file_id": "fid-1", "description": "ухмылка", "emotion": "ирония"})
            ])

    monkeypatch.setattr(sticker_store, "get_client", lambda: _FakeClient())

    # 1) Success path uses :embedContent directly once.
    def fake_post_ok(url, headers, body, timeout=60.0, max_retries=8):
        urls.append((url, timeout, max_retries))
        return {"embedding": {"values": [1.0, 0.0]}}

    monkeypatch.setattr(sticker_store, "_post_embed", fake_post_ok)
    hits = sticker_store.search_stickers("ирония", top_k=3, min_score=0.5)
    assert len(hits) == 1
    assert hits[0]["file_id"] == "fid-1"
    assert len(urls) == 1
    assert urls[0][0].endswith(":embedContent")
    assert urls[0][1] == 10.0
    assert urls[0][2] == 1

    # 2) Timeout / 500 path makes only 1 HTTP call (<=10s), never falls back to a 2nd call.
    urls.clear()

    def fake_post_timeout(url, headers, body, timeout=60.0, max_retries=8):
        urls.append((url, timeout, max_retries))
        raise TimeoutError("10s timeout")

    monkeypatch.setattr(sticker_store, "_post_embed", fake_post_timeout)
    assert sticker_store.search_stickers("ирония", top_k=3, min_score=0.5) == []
    assert len(urls) == 1
    assert urls[0][0].endswith(":embedContent")


def test_sync_from_file_recreate_missing_key_preserves_live_collection(
    monkeypatch, tmp_path
):
    """M26: recreate=True must not wipe live collection when GEMINI_API_KEY is empty."""
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps([{"filename": "f1", "emotion": "радость"}]),
        encoding="utf-8",
    )

    events = []

    class _FakeClient:
        def collection_exists(self, name):
            return True

        def delete_collection(self, name):
            events.append("delete")

        def create_collection(self, **kwargs):
            events.append("create")

        def upsert(self, **kwargs):
            events.append("upsert")

    monkeypatch.setattr(sticker_store, "get_client", lambda: _FakeClient())
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        sticker_store.sync_from_file(path, recreate=True, force_all=True)

    assert events == []


def test_sync_from_file_recreate_embed_failure_preserves_live_collection(
    monkeypatch, tmp_path
):
    """M26: recreate=True must not wipe live collection if Gemini fails mid-embedding."""
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps([
            {"filename": "f1", "emotion": "радость"},
            {"filename": "f2", "emotion": "грусть"},
            {"filename": "f3", "emotion": "шок"},
        ]),
        encoding="utf-8",
    )

    events = []
    embed_calls = 0

    class _FakeClient:
        def collection_exists(self, name):
            return True

        def delete_collection(self, name):
            events.append("delete")

        def create_collection(self, **kwargs):
            events.append("create")

        def upsert(self, **kwargs):
            events.append("upsert")

    def flaky_embed(texts, **kwargs):
        nonlocal embed_calls
        embed_calls += 1
        if embed_calls == 2:
            raise sticker_store._RateLimited("429 on second batch")
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(sticker_store, "get_client", lambda: _FakeClient())
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(sticker_store, "embed_texts", flaky_embed)

    with pytest.raises(sticker_store._RateLimited, match="429"):
        sticker_store.sync_from_file(
            path, batch_size=2, sleep_between=0.0, recreate=True, force_all=True
        )

    assert embed_calls == 2
    assert events == []


def test_sync_from_file_recreate_embeds_all_before_deleting_collection(
    monkeypatch, tmp_path
):
    """M26: recreate=True embeds all batches first, then recreates and upserts."""
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps([
            {"filename": "f1", "emotion": "радость"},
            {"filename": "f2", "emotion": "грусть"},
            {"filename": "f3", "emotion": "шок"},
        ]),
        encoding="utf-8",
    )

    events = []
    progress_calls = []

    class _CountRes:
        def __init__(self, count):
            self.count = count

    class _FakeClient:
        def __init__(self):
            self.stored = ["old-orphan"]

        def collection_exists(self, name):
            return True

        def delete_collection(self, name):
            events.append("delete")
            self.stored.clear()

        def create_collection(self, **kwargs):
            events.append("create")

        def upsert(self, collection_name, points):
            events.append(("upsert", len(points)))
            self.stored.extend(p.id for p in points)

        def count(self, name, exact=True):
            return _CountRes(len(self.stored))

    def fake_embed(texts, **kwargs):
        events.append(("embed", len(texts)))
        return [[1.0, 0.0] for _ in texts]

    client = _FakeClient()
    monkeypatch.setattr(sticker_store, "get_client", lambda: client)
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(sticker_store, "embed_texts", fake_embed)

    res = sticker_store.sync_from_file(
        path,
        batch_size=2,
        sleep_between=0.0,
        recreate=True,
        force_all=True,
        on_progress=lambda done, total: progress_calls.append((done, total)),
    )

    assert res == {"in_file": 3, "already": 0, "added": 3, "total": 3}
    assert events == [
        ("embed", 2),
        ("embed", 1),
        "delete",
        "create",
        ("upsert", 2),
        ("upsert", 1),
    ]
    assert progress_calls == [(2, 3), (3, 3)]
