"""
Векторное хранилище стикеров в Qdrant.

Общий модуль для:
  - scripts/build_sticker_index.py (one-off jsonl -> Qdrant indexing)
  - berangaria/tools/dispatch.py (runtime lookup by description via the send_sticker tool)

Эмбеддинги считаем той же моделью, что и mem0 (Gemini `EMBEDDING_MODEL`),
but straight over REST (like berangaria/media/vision.py) — for control over batching,
outputDimensionality и taskType. Индекс и запрос идут в ОДНОМ пространстве:
  - индексация: taskType=RETRIEVAL_DOCUMENT
  - поиск:      taskType=RETRIEVAL_QUERY
Вектора L2-нормализуем и храним с косинусной метрикой.
"""

import logging
import math
import os
import time
import uuid

import httpx

from berangaria.config import (
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    QDRANT_HOST,
    QDRANT_PATH,
    QDRANT_PORT,
    STICKER_COLLECTION,
    STICKER_DIMS,
    STICKER_MIN_SCORE,
    STICKER_TOP_K,
)

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Стабильный namespace, чтобы point_id детерминированно выводился из file_id
# (переиндексация идемпотентна — дублей не появляется).
_STICKER_NS = uuid.UUID("5f3d8c1a-1c2b-4e7a-9b6d-0a1b2c3d4e5f")


# ============================ ЭМБЕДДИНГИ ============================

def _l2_normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


class _RateLimited(Exception):
    """Внутренний сигнал: упёрлись в лимит запросов (429) — уже переждали, но исчерпали ретраи."""


def _parse_retry_delay(resp) -> float:
    """Достаёт рекомендованную паузу из тела ошибки Gemini (RetryInfo.retryDelay='36s')."""
    try:
        for d in resp.json().get("error", {}).get("details", []):
            rd = d.get("retryDelay")
            if rd and rd.endswith("s"):
                return float(rd[:-1])
    except Exception:
        pass
    return 0.0


def _post_embed(url, headers, body, timeout=60.0, max_retries=8):
    """
    POST к Gemini с ретраями на 429 (rate limit) и 503 (overloaded).
    На лимите ЖДЁТ (по retryDelay из ответа, иначе экспоненциально до 65с) и повторяет,
    а не падает — чтобы один прогон дозаливал всё без ручных рестартов.
    Ошибки вроде 400 (напр. батч не поддерживается) пробрасывает сразу — для фолбэка.
    """
    delay = 10.0
    last = None
    for attempt in range(max_retries):
        with httpx.Client(timeout=timeout) as client:
            r = client.post(url, headers=headers, json=body)
        if r.status_code == 200:
            return r.json()
        last = r
        if r.status_code in (429, 503):
            # Перед сдачей ждать бессмысленно: попыток больше не осталось.
            # Важно для интерактивного пути, где max_retries=1.
            if attempt + 1 >= max_retries:
                break
            wait = _parse_retry_delay(r) or delay
            wait = min(wait, 65.0)
            logger.warning(
                f"⏳ [yellow]Gemini {r.status_code} (лимит), жду {wait:.0f}s и повторяю "
                f"(попытка {attempt + 1}/{max_retries})[/]"
            )
            time.sleep(wait)
            delay = min(delay * 2, 65.0)
            continue
        # прочие коды — не ретраим, пусть решает вызывающий (фолбэк на поштучный и т.п.)
        r.raise_for_status()
    # Исчерпали ретраи по лимиту
    raise _RateLimited(f"rate limit не отпустил после {max_retries} попыток (last={last.status_code if last else '?'})")


def _embed_batch_request(texts, task_type, timeout=60.0, max_retries=8):
    """Один вызов :batchEmbedContents (с ретраями на лимит). Возвращает list[list[float]] или бросает."""
    url = f"{GEMINI_API_BASE}/models/{EMBEDDING_MODEL}:batchEmbedContents"
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}
    body = {
        "requests": [
            {
                "model": f"models/{EMBEDDING_MODEL}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
                "outputDimensionality": STICKER_DIMS,
            }
            for t in texts
        ]
    }
    data = _post_embed(url, headers, body, timeout=timeout, max_retries=max_retries)
    vecs = [_l2_normalize(e["values"]) for e in data["embeddings"]]
    if len(vecs) != len(texts):
        raise ValueError(
            f"batchEmbedContents returned {len(vecs)} embeddings for {len(texts)} texts"
        )
    return vecs


def _embed_single_request(text, task_type, timeout=60.0, max_retries=8):
    """Фолбэк: один текст через :embedContent (с ретраями на лимит)."""
    url = f"{GEMINI_API_BASE}/models/{EMBEDDING_MODEL}:embedContent"
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}
    body = {
        "model": f"models/{EMBEDDING_MODEL}",
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
        "outputDimensionality": STICKER_DIMS,
    }
    data = _post_embed(url, headers, body, timeout=timeout, max_retries=max_retries)
    return _l2_normalize(data["embedding"]["values"])


def embed_texts(
    texts,
    task_type="RETRIEVAL_DOCUMENT",
    batch_size=50,
    sleep_between=0.0,
    timeout=60.0,
    max_retries=8,
):
    """
    Считает эмбеддинги для списка текстов. Для одиночного текста сразу вызывает
    :embedContent (один HTTP-запрос без фолбэка и двойного таймаута — критично
    для интерактивного search_stickers). Для нескольких текстов пытается батчить
    (1 HTTP-запрос на batch_size текстов — экономит дневной лимит запросов), а при
    отказе батч-эндпоинта откатывается на поштучные запросы.

    sleep_between — пауза (сек) между HTTP-запросами (троттлинг под RPM/TPM).
    max_retries — сколько раз ждать на 429/503. Дефолт 8 рассчитан на массовую
    индексацию, где прогон обязан дойти до конца. Интерактивным вызовам столько
    нельзя: 8 попыток дают до ~395 с time.sleep в потоке, пока чат держит
    turn-lock, — поэтому search_stickers передаёт своё маленькое значение.
    Возвращает list[list[float]] той же длины и порядка, что texts.
    """
    if not (GEMINI_API_KEY or "").strip():
        raise RuntimeError("GEMINI_API_KEY не задан — эмбеддинги стикеров недоступны")

    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        if len(chunk) == 1:
            vecs = [
                _embed_single_request(
                    chunk[0], task_type, timeout=timeout, max_retries=max_retries
                )
            ]
        else:
            try:
                vecs = _embed_batch_request(
                    chunk, task_type, timeout=timeout, max_retries=max_retries
                )
            except _RateLimited:
                raise  # лимит, а не «батч не поддерживается» — поштучно не спасёт, чистим наверх
            except Exception as e:
                logger.warning(f"⚠️ batchEmbedContents не сработал ({e}); откат на поштучный режим")
                vecs = []
                for t in chunk:
                    vecs.append(
                        _embed_single_request(
                            t, task_type, timeout=timeout, max_retries=max_retries
                        )
                    )
                    if sleep_between:
                        time.sleep(sleep_between)
        out.extend(vecs)
        if sleep_between:
            time.sleep(sleep_between)
    return out


# ============================ QDRANT ============================

_local_qdrant_client = None
_local_qdrant_path = None


def get_client():
    global _local_qdrant_client, _local_qdrant_path
    from qdrant_client import QdrantClient

    if QDRANT_PATH:
        target = os.path.join(QDRANT_PATH, "stickers")
        if _local_qdrant_client is None or _local_qdrant_path != target:
            os.makedirs(target, exist_ok=True)
            _local_qdrant_client = QdrantClient(path=target)
            _local_qdrant_path = target
        return _local_qdrant_client
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


# franchise tags that add no retrieval signal (generic buckets).
_NOISE_FRANCHISE = {None, "", "meme", "other", "unknown"}


def _join_list(value) -> str | None:
    """Normalize a list/str field into a comma-separated non-empty string."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ", ".join(parts) if parts else None
    text = str(value).strip()
    return text or None


def sticker_text(rec: dict) -> str:
    """
    Text embedded for a sticker. Order matches how send_sticker queries look:
    emotion / occasion first, visual description last.

    Supports the v3 catalogue fields (situation, use_cases, secondary_emotions,
    action, text_on_sticker) and the older emotion+keywords+description shape.
    franchise=meme|other is dropped as noise.
    """
    franchise = rec.get("franchise")
    if franchise in _NOISE_FRANCHISE:
        franchise = None

    parts = [
        _join_list(rec.get("emotion")),
        _join_list(rec.get("secondary_emotions")),
        _join_list(rec.get("action")),
        _join_list(rec.get("use_cases")),
        _join_list(rec.get("situation")),
        _join_list(rec.get("keywords")),
        _join_list(rec.get("character")),
        _join_list(franchise),
        _join_list(rec.get("description")),
    ]
    text_on = _join_list(rec.get("text_on_sticker"))
    if text_on:
        parts.append(f"текст: {text_on}")
    return " | ".join(p for p in parts if p)


def point_id(file_id: str) -> str:
    return str(uuid.uuid5(_STICKER_NS, file_id))


def ensure_collection(client=None, recreate=False):
    """Создаёт коллекцию стикеров, если её нет. recreate=True пересоздаёт с нуля."""
    from qdrant_client.models import Distance, VectorParams
    client = client or get_client()
    exists = client.collection_exists(STICKER_COLLECTION)
    if exists and recreate:
        client.delete_collection(STICKER_COLLECTION)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=STICKER_COLLECTION,
            vectors_config=VectorParams(size=STICKER_DIMS, distance=Distance.COSINE),
        )
        logger.info(f"🆕 Коллекция '{STICKER_COLLECTION}' создана (dims={STICKER_DIMS}, cosine)")
    return client


def _build_sticker_points(records, vecs):
    from qdrant_client.models import PointStruct

    if len(vecs) != len(records):
        raise ValueError(
            f"embed_texts returned {len(vecs)} vectors for {len(records)} stickers"
        )
    points = []
    for r, v in zip(records, vecs, strict=True):
        fid = r.get("filename")
        if not fid:
            continue
        points.append(PointStruct(
            id=point_id(fid),
            vector=v,
            payload={
                "file_id": fid,
                "description": r.get("description"),
                "keywords": r.get("keywords") or [],
                "emotion": r.get("emotion"),
                "secondary_emotions": r.get("secondary_emotions") or [],
                "use_cases": r.get("use_cases") or [],
                "situation": r.get("situation"),
                "action": r.get("action"),
                "character": r.get("character"),
                "franchise": r.get("franchise"),
            },
        ))
    return points


def upsert_stickers(records, client=None, batch_size=50, sleep_between=0.0, on_progress=None):
    """
    Индексирует записи стикеров (list[dict]) в Qdrant.
    Каждая запись должна содержать 'filename' (Telegram file_id) и описание.
    Возвращает число залитых точек.
    """
    client = ensure_collection(client)

    total = 0
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        texts = [sticker_text(r) for r in chunk]
        vecs = embed_texts(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=batch_size,
            sleep_between=sleep_between,
        )
        points = _build_sticker_points(chunk, vecs)
        if points:
            client.upsert(collection_name=STICKER_COLLECTION, points=points)
            total += len(points)
        if on_progress:
            on_progress(min(i + batch_size, len(records)), len(records))
    return total


def collection_count(client=None) -> int:
    client = client or get_client()
    if not client.collection_exists(STICKER_COLLECTION):
        return 0
    return client.count(STICKER_COLLECTION, exact=True).count


def existing_ids(ids, client=None, batch=256) -> set:
    """Возвращает множество point_id (из переданных), которые УЖЕ есть в коллекции."""
    client = client or get_client()
    if not client.collection_exists(STICKER_COLLECTION):
        return set()
    found = set()
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        pts = client.retrieve(
            collection_name=STICKER_COLLECTION,
            ids=chunk, with_payload=False, with_vectors=False,
        )
        for p in pts:
            found.add(str(p.id))
    return found


def missing_records(records, client=None):
    """Из списка записей стикеров оставляет только те, которых ещё нет в коллекции
    (сравнение по детерминированному point_id из file_id). Записи без file_id отбрасываются."""
    client = client or get_client()
    ids = [point_id(r["filename"]) for r in records if r.get("filename")]
    have = existing_ids(ids, client)
    out = []
    for r in records:
        fid = r.get("filename")
        if fid and point_id(fid) not in have:
            out.append(r)
    return out


def load_sticker_records(path) -> list[dict]:
    """Load a sticker catalogue from ``.json`` (array) or ``.jsonl`` (one object per line)."""
    import json

    path = str(path)
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    if not raw.strip():
        return []

    # JSON array / object first (current catalogue is data/stickers_clean.json).
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        # Optional wrapper shapes: {"stickers": [...]} or id -> record.
        if isinstance(data.get("stickers"), list):
            return [row for row in data["stickers"] if isinstance(row, dict)]
        values = list(data.values())
        if values and all(isinstance(row, dict) for row in values):
            return values  # type: ignore[return-value]
        return [data]

    # Fallback: JSONL (legacy data/stickers_clean.jsonl).
    recs: list[dict] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict):
            recs.append(row)
    return recs


# ---- Маркер версии формата индекса (для авто-миграции при старте) ----
# Лежит рядом с bot_state.db (том bot_data → переживает деплой).

def _version_marker_path():
    db = os.environ.get("BOT_DB_PATH", "bot_state.db")
    return os.path.join(os.path.dirname(os.path.abspath(db)), "sticker_index.version")


def get_applied_version() -> int:
    try:
        with open(_version_marker_path(), encoding="utf-8") as f:
            return int((f.read() or "0").strip() or 0)
    except Exception:
        return 0


def set_applied_version(v: int) -> None:
    try:
        with open(_version_marker_path(), "w", encoding="utf-8") as f:
            f.write(str(int(v)))
    except Exception as e:
        logger.warning(f"⚠️ Не удалось записать маркер версии индекса стикеров: {e}")


def sync_from_file(path, limit=None, batch_size=50, sleep_between=1.5,
                   recreate=False, force_all=False, on_progress=None):
    """
    Sync Qdrant stickers collection from a catalogue file (.json or .jsonl).
      - default: upsert only missing file_ids;
      - force_all=True: re-embed every catalogue row and upsert (same point ids);
      - recreate=True: verify GEMINI_API_KEY and embed all catalogue rows first,
        then drop and recreate the collection and upsert the precomputed vectors
        (so missing keys or Gemini failures/rate limits never wipe the live index).
    Blocking (embed + Qdrant) — call from a worker thread.
    """
    records = load_sticker_records(path)
    client = get_client()
    if recreate:
        if not (GEMINI_API_KEY or "").strip():
            raise RuntimeError(
                "GEMINI_API_KEY не задан — пересоздание индекса стикеров отменено"
            )
        new = [r for r in records if r.get("filename")]
        if limit:
            new = new[:limit]
        if not new:
            ensure_collection(client, recreate=True)
            return {"in_file": len(records), "already": 0, "added": 0, "total": 0}
        point_batches = []
        for i in range(0, len(new), batch_size):
            chunk = new[i:i + batch_size]
            texts = [sticker_text(r) for r in chunk]
            vecs = embed_texts(
                texts,
                task_type="RETRIEVAL_DOCUMENT",
                batch_size=batch_size,
                sleep_between=sleep_between,
            )
            point_batches.append(_build_sticker_points(chunk, vecs))
        ensure_collection(client, recreate=True)
        added = 0
        done = 0
        for batch in point_batches:
            if batch:
                client.upsert(collection_name=STICKER_COLLECTION, points=batch)
                added += len(batch)
            done += len(batch)
            if on_progress:
                on_progress(min(done, len(new)), len(new))
        return {
            "in_file": len(records),
            "already": 0,
            "added": added,
            "total": collection_count(client),
        }

    already = collection_count(client)
    if force_all:
        ensure_collection(client)  # создать, если нет; существующие точки перезапишем upsert'ом
        new = [r for r in records if r.get("filename")]
    else:
        new = missing_records(records, client)
    if limit:
        new = new[:limit]
    if not new:
        return {"in_file": len(records), "already": already, "added": 0, "total": already}
    added = upsert_stickers(
        new, client=client,
        batch_size=batch_size, sleep_between=sleep_between, on_progress=on_progress,
    )
    return {"in_file": len(records), "already": already, "added": added,
            "total": collection_count(client)}


# ============================ ПОИСК (рантайм) ============================

def search_stickers(query: str, top_k: int | None = None, min_score: float | None = None):
    """
    Ищет подходящие стикеры по текстовому описанию.
    Возвращает list[dict]: {file_id, description, emotion, score}, отсортированный
    по убыванию score, только выше порога min_score. Пустой список — ничего не найдено
    или коллекция недоступна (вызывающий код тогда просто не шлёт стикер).
    """
    top_k = top_k or STICKER_TOP_K
    min_score = STICKER_MIN_SCORE if min_score is None else min_score
    try:
        client = get_client()
        if not client.collection_exists(STICKER_COLLECTION):
            logger.warning(f"⚠️ Коллекция '{STICKER_COLLECTION}' не найдена — стикеры не проиндексированы")
            return []
        # Интерактивный путь: ход чата держит turn-lock, ждать лимит Gemini
        # минутами здесь нельзя. Не нашли за один заход — отвечаем без стикера.
        vec = embed_texts(
            [query], task_type="RETRIEVAL_QUERY", timeout=10.0, max_retries=1
        )[0]
        res = client.query_points(
            collection_name=STICKER_COLLECTION,
            query=vec,
            limit=top_k,
            with_payload=True,
        )
        out = []
        for p in res.points:
            if p.score is None or p.score < min_score:
                continue
            pl = p.payload or {}
            out.append({
                "file_id": pl.get("file_id"),
                "description": pl.get("description"),
                "emotion": pl.get("emotion"),
                "keywords": pl.get("keywords") or [],
                "franchise": pl.get("franchise"),
                "score": p.score,
            })
        return out
    except Exception as e:
        logger.error(f"❌ Ошибка поиска стикера: {e}")
        return []
