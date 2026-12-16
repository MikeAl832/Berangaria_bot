"""Catalogue load + embed-text formula for the v3 sticker pack."""
import json
import random
from pathlib import Path

import httpx
import pytest

from berangaria.core import http_pool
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


def test_embed_requests_reuse_pooled_sync_client_and_pass_per_request_timeout(monkeypatch):
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    http_pool.close_all_sync_clients()
    timeouts: list[dict | None] = []
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        timeouts.append(request.extensions.get("timeout"))
        if str(request.url).endswith(":batchEmbedContents"):
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [3.0, 4.0]}, {"values": [0.0, 5.0]}]},
            )
        return httpx.Response(200, json={"embedding": {"values": [3.0, 4.0]}})

    try:
        pooled = http_pool.get_sync_client("gemini_embed")
        pooled._transport = httpx.MockTransport(handler)

        single = sticker_store._embed_single_request(
            "ирония", "RETRIEVAL_QUERY", timeout=7.5, max_retries=1
        )
        batch = sticker_store._embed_batch_request(
            ["один", "два"], "RETRIEVAL_DOCUMENT", timeout=25.0, max_retries=1
        )

        assert single == pytest.approx([0.6, 0.8])
        assert batch[0] == pytest.approx([0.6, 0.8])
        assert batch[1] == pytest.approx([0.0, 1.0])
        assert http_pool.get_sync_client("gemini_embed") is pooled
        assert pooled.is_closed is False
        assert len(urls) == 2
        assert urls[0].endswith(":embedContent")
        assert urls[1].endswith(":batchEmbedContents")
        assert timeouts[0]["read"] == pytest.approx(7.5)
        assert timeouts[1]["read"] == pytest.approx(25.0)
    finally:
        http_pool.close_all_sync_clients()


def test_post_embed_uses_legacy_client_when_httpx_client_is_monkeypatched(monkeypatch):
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    http_pool.close_all_sync_clients()
    seen: list[tuple[str, float]] = []

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"embedding": {"values": [3.0, 4.0]}}

    class _FakeSyncClient:
        def __init__(self, timeout=None):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            seen.append((url, self.timeout))
            return _FakeResponse()

    monkeypatch.setattr(sticker_store.httpx, "Client", _FakeSyncClient)

    vec = sticker_store._embed_single_request(
        "ухмылка", "RETRIEVAL_QUERY", timeout=9.0, max_retries=1
    )

    assert vec == pytest.approx([0.6, 0.8])
    assert len(seen) == 1
    assert seen[0][0].endswith(":embedContent")
    assert seen[0][1] == 9.0
    assert http_pool._sync_clients == {}


def test_build_learned_sticker_record_normalizes_v3_fields():
    rec = sticker_store.build_learned_sticker_record(
        file_id=" CAACAgIAA_real ",
        file_unique_id=" AgAD_123 ",
        set_name=" funny_cats ",
        emoji=" 😂 ",
        caption_data={
            "description": "  Кот смеётся до слёз ",
            "emotion": " смех ",
            "secondary_emotions": ["ирония", " ", "ирония", True, "веселье"],
            "action": "катается по полу",
            "use_cases": "когда шутка зашла, ор выше гор",
            "situation": "После смешной шутки",
            "keywords": ["кот", "ржу", "кот"],
            "character": False,
            "franchise": None,
            "text_on_sticker": "АХАХА",
        },
    )

    assert rec == {
        "filename": "tg_AgAD_123.webp",
        "file_id": "CAACAgIAA_real",
        "file_unique_id": "AgAD_123",
        "set_name": "funny_cats",
        "emoji": "😂",
        "description": "Кот смеётся до слёз",
        "emotion": "смех",
        "secondary_emotions": ["ирония", "веселье"],
        "action": "катается по полу",
        "use_cases": ["когда шутка зашла", "ор выше гор"],
        "situation": "После смешной шутки",
        "keywords": ["кот", "ржу"],
        "character": "",
        "franchise": "",
        "text_on_sticker": "АХАХА",
    }
    embedded = sticker_text(rec)
    assert "смех" in embedded
    assert "текст: АХАХА" in embedded
    assert "False" not in embedded


def test_build_learned_sticker_record_rejects_empty_ids():
    with pytest.raises(ValueError, match="file_id"):
        sticker_store.build_learned_sticker_record(
            file_id="  ",
            file_unique_id="AgAD_1",
            set_name="s",
            emoji="😀",
            caption_data={},
        )
    with pytest.raises(ValueError, match="file_unique_id"):
        sticker_store.build_learned_sticker_record(
            file_id="CAAC_1",
            file_unique_id="",
            set_name="s",
            emoji="😀",
            caption_data={},
        )


def test_upsert_stickers_stores_text_on_sticker_and_sendable_file_id(monkeypatch):
    captured_points = []

    class _FakeClient:
        def collection_exists(self, name):
            return True

        def upsert(self, collection_name, points):
            captured_points.extend(points)

    monkeypatch.setattr(
        sticker_store,
        "embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] for _ in texts],
    )

    learned = sticker_store.build_learned_sticker_record(
        file_id="CAAC_LEARNED_REAL",
        file_unique_id="UID_42",
        set_name="pack_one",
        emoji="😎",
        caption_data={
            "description": "Кот в очках",
            "emotion": "крутость",
            "text_on_sticker": "deal with it",
        },
    )
    records = [
        {
            "filename": "CAAC_CAT_1",
            "emotion": "отказ",
            "description": "Машет рукой",
            "text_on_sticker": "не хочу",
        },
        {
            "filename": "CAAC_CAT_2",
            "emotion": "грусть",
            "description": "Дождь",
        },
        learned,
    ]

    added = sticker_store.upsert_stickers(records, client=_FakeClient(), batch_size=10)

    assert added == 3
    assert len(captured_points) == 3

    p_cat_1, p_cat_2, p_learned = captured_points
    assert p_cat_1.id == sticker_store.point_id("CAAC_CAT_1")
    assert p_cat_1.payload["file_id"] == "CAAC_CAT_1"
    assert p_cat_1.payload["text_on_sticker"] == "не хочу"

    assert p_cat_2.id == sticker_store.point_id("CAAC_CAT_2")
    assert p_cat_2.payload["file_id"] == "CAAC_CAT_2"
    assert p_cat_2.payload["text_on_sticker"] == ""

    assert p_learned.id == sticker_store.point_id("tg_UID_42.webp")
    assert p_learned.payload["file_id"] == "CAAC_LEARNED_REAL"
    assert p_learned.payload["text_on_sticker"] == "deal with it"
    assert p_learned.payload["file_unique_id"] == "UID_42"
    assert p_learned.payload["set_name"] == "pack_one"
    assert p_learned.payload["emoji"] == "😎"


def test_search_stickers_returns_text_on_sticker_field(monkeypatch):
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")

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
                _Point(
                    0.88,
                    {
                        "file_id": "fid-text",
                        "description": "Указывает пальцем",
                        "emotion": "сарказм",
                        "text_on_sticker": "ну конечно",
                    },
                ),
                _Point(
                    0.75,
                    {
                        "file_id": "fid-legacy",
                        "description": "Старый стикер без поля",
                        "emotion": "радость",
                    },
                ),
            ])

    monkeypatch.setattr(sticker_store, "get_client", lambda: _FakeClient())
    monkeypatch.setattr(
        sticker_store,
        "embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] for _ in texts],
    )

    hits = sticker_store.search_stickers("сарказм", top_k=5, min_score=0.25)

    assert len(hits) == 2
    assert hits[0]["file_id"] == "fid-text"
    assert hits[0]["text_on_sticker"] == "ну конечно"
    assert hits[1]["file_id"] == "fid-legacy"
    assert hits[1]["text_on_sticker"] == ""


def test_sync_from_file_merges_and_deduplicates_extra_records_incremental(
    monkeypatch, tmp_path
):
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps([
            {"filename": "f1", "emotion": "радость"},
            {"filename": "f2", "emotion": "грусть"},
        ]),
        encoding="utf-8",
    )

    class _CountRes:
        def __init__(self, count):
            self.count = count

    class _RecPoint:
        def __init__(self, pid):
            self.id = pid

    class _FakeClient:
        def __init__(self):
            # f1 is already in Qdrant; f2 and learned stickers are missing.
            self.points = {sticker_store.point_id("f1"): None}

        def collection_exists(self, name):
            return True

        def retrieve(self, collection_name, ids, with_payload=False, with_vectors=False):
            return [_RecPoint(pid) for pid in ids if pid in self.points]

        def upsert(self, collection_name, points):
            for p in points:
                self.points[str(p.id)] = p

        def count(self, name, exact=True):
            return _CountRes(len(self.points))

    client = _FakeClient()
    monkeypatch.setattr(sticker_store, "get_client", lambda: client)
    monkeypatch.setattr(
        sticker_store,
        "embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] for _ in texts],
    )

    learned_a = sticker_store.build_learned_sticker_record(
        file_id="CAAC_A",
        file_unique_id="U1",
        set_name="s1",
        emoji="🔥",
        caption_data={"emotion": "огонь", "text_on_sticker": "топ"},
    )
    learned_a_dup_uid = {
        "filename": "tg_U1_alt.webp",
        "file_id": "CAAC_A_ALT",
        "file_unique_id": "U1",
        "emotion": "дубль",
    }
    dup_filename = {"filename": "f2", "emotion": "грусть-дубль"}

    res = sticker_store.sync_from_file(
        path,
        sleep_between=0.0,
        extra_records=[dup_filename, learned_a, learned_a_dup_uid],
    )

    assert res == {"in_file": 3, "already": 1, "added": 2, "total": 3}
    learned_pt = client.points[sticker_store.point_id("tg_U1.webp")]
    assert learned_pt.payload["file_id"] == "CAAC_A"
    assert learned_pt.payload["text_on_sticker"] == "топ"


def test_sync_from_file_recreate_preserves_extra_records_learned_packs(
    monkeypatch, tmp_path
):
    path = tmp_path / "pack.json"
    path.write_text(
        json.dumps([{"filename": "cat_1", "emotion": "радость"}]),
        encoding="utf-8",
    )

    class _CountRes:
        def __init__(self, count):
            self.count = count

    class _FakeClient:
        def __init__(self):
            self.points = {}
            self.recreated = False

        def collection_exists(self, name):
            return True

        def delete_collection(self, name):
            self.points.clear()
            self.recreated = True

        def create_collection(self, **kwargs):
            pass

        def upsert(self, collection_name, points):
            for p in points:
                self.points[str(p.id)] = p

        def count(self, name, exact=True):
            return _CountRes(len(self.points))

    client = _FakeClient()
    monkeypatch.setattr(sticker_store, "get_client", lambda: client)
    monkeypatch.setattr(sticker_store, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        sticker_store,
        "embed_texts",
        lambda texts, **kwargs: [[1.0, 0.0] for _ in texts],
    )

    learned = sticker_store.build_learned_sticker_record(
        file_id="CAAC_LEARNED_KEEP",
        file_unique_id="KEEP_1",
        set_name="my_pack",
        emoji="😎",
        caption_data={"emotion": "уверенность", "description": "Босс"},
    )

    res = sticker_store.sync_from_file(
        path,
        sleep_between=0.0,
        recreate=True,
        extra_records=[learned],
    )

    assert client.recreated is True
    assert res == {"in_file": 2, "already": 0, "added": 2, "total": 2}
    assert sticker_store.point_id("cat_1") in client.points
    assert sticker_store.point_id("tg_KEEP_1.webp") in client.points
    assert (
        client.points[sticker_store.point_id("tg_KEEP_1.webp")].payload["file_id"]
        == "CAAC_LEARNED_KEEP"
    )


def test_select_sticker_candidate_filters_threshold_and_invalid_scores(monkeypatch):
    monkeypatch.setattr(sticker_store, "STICKER_MIN_SCORE", 0.25)

    assert sticker_store.select_sticker_candidate([]) is None
    assert (
        sticker_store.select_sticker_candidate([
            {"file_id": "low", "score": 0.24},
            {"file_id": "none", "score": None},
            {"file_id": "nan", "score": float("nan")},
            {"file_id": "bool", "score": True},
        ])
        is None
    )

    exact = sticker_store.select_sticker_candidate([
        {"file_id": "low", "score": 0.1},
        {"file_id": "edge", "score": 0.25},
    ])
    assert exact is not None
    assert exact["file_id"] == "edge"


def test_select_sticker_candidate_avoids_recent_and_falls_back_when_all_recent():
    candidates = [
        {"file_id": "top", "score": 0.95},
        {"file_id": "second", "score": 0.40},
    ]

    # When 'top' was recently sent, 'second' must be chosen deterministically.
    for seed in range(20):
        picked = sticker_store.select_sticker_candidate(
            candidates,
            recent_file_ids=["top"],
            rng=random.Random(seed),
        )
        assert picked is not None
        assert picked["file_id"] == "second"

    # When every eligible candidate was recently sent, fall back to eligible pool.
    picked = sticker_store.select_sticker_candidate(
        candidates,
        recent_file_ids=["top", "second"],
        rng=random.Random(42),
    )
    assert picked is not None
    assert picked["file_id"] in {"top", "second"}


def test_select_sticker_candidate_softmax_prefers_strong_matches_with_variety():
    rng = random.Random(12345)

    # Strong match (0.85) vs marginal match (0.30) at T=0.08: strong match dominates.
    wide_gap = [
        {"file_id": "strong", "score": 0.85},
        {"file_id": "weak", "score": 0.30},
    ]
    strong_wins = sum(
        1
        for _ in range(400)
        if sticker_store.select_sticker_candidate(wide_gap, temperature=0.08, rng=rng)[
            "file_id"
        ]
        == "strong"
    )
    assert strong_wins > 380

    # Close strong matches (0.78 vs 0.74) at T=0.08: top wins more often, both appear.
    close_gap = [
        {"file_id": "a", "score": 0.78},
        {"file_id": "b", "score": 0.74},
    ]
    a_wins = sum(
        1
        for _ in range(400)
        if sticker_store.select_sticker_candidate(close_gap, temperature=0.08, rng=rng)[
            "file_id"
        ]
        == "a"
    )
    assert 200 < a_wins < 340

    # temperature <= 0 falls back to deterministic argmax.
    best = sticker_store.select_sticker_candidate(
        [{"file_id": "b", "score": 0.74}, {"file_id": "a", "score": 0.78}],
        temperature=0.0,
    )
    assert best is not None
    assert best["file_id"] == "a"
