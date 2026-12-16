# Глобальные состояния бота
import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, TypeAlias

from berangaria.core.paths import project_path

logger = logging.getLogger(__name__)

HistoryEntry: TypeAlias = dict[str, Any]
HistoryList: TypeAlias = list[HistoryEntry]

# История сообщений по ключу (private_X или group_Y)
histories: dict[str, HistoryList] = {}

# Тайм-ауты для рандомных ответов
random_reply_cooldown: dict[int, float] = {}

# Версия последней человеческой активности в группе. Каждый новый message/event
# получает монотонный token; ambient-кандидат отвечает только если к моменту
# debounce он всё ещё последний. Это отсекает встревания, когда собеседник уже
# успел ответить или поставить реакцию.
group_activity_versions: dict[int, int] = {}

# Момент последнего успешного ответа Бер на явный групповой пинг. Состояние
# намеренно только runtime: после рестарта бот снова считается «не в комнате».
bot_presence_started_at: dict[int, float] = {}

DEFAULT_RANDOM_REPLY_CHANCE = 10
MEMORY_SOURCE_MAX_ATTEMPTS = 5
MEMORY_RETRY_BASE_DELAY_SECONDS = 15.0
MEMORY_RETRY_MAX_DELAY_SECONDS = 300.0
_MEMORY_SCOPE_RE = re.compile(r"^(?:private|group)_-?\d+$")


def is_valid_memory_scope(scope: str) -> bool:
    """Проверяет канонический ключ области долговременной памяти."""
    return bool(_MEMORY_SCOPE_RE.fullmatch(scope or ""))


class RuntimeSettingKey(str, Enum):
    RANDOM_REPLY_CHANCE = "random_reply_chance"
    ALLOWED_USERS_EXTRA = "allowed_users_extra"
    ALLOWED_USERS_REVOKED = "allowed_users_revoked"
    ALLOWED_GROUPS_EXTRA = "allowed_groups_extra"
    ALLOWED_GROUPS_REVOKED = "allowed_groups_revoked"


@dataclass(frozen=True)
class RuntimeSettings:
    random_reply_chance: int
    allowed_users_extra: frozenset[int] = frozenset()
    allowed_users_revoked: frozenset[int] = frozenset()
    allowed_groups_extra: frozenset[int] = frozenset()
    allowed_groups_revoked: frozenset[int] = frozenset()


@dataclass(frozen=True)
class MemorySourceRecord:
    id: int
    scope: str
    author_id: str
    author_name: str
    message_id: int
    created_at: float
    text: str
    status: str
    attempts: int
    last_error: str | None
    context_text: str = ""
    next_attempt_at: float = 0.0
    needs_reconcile: bool = False


@dataclass(frozen=True)
class MemoryFactRecord:
    id: int
    scope: str
    subject_id: str
    fact_key: str
    fact: str
    source_id: int
    source_quote: str
    source_message_id: int
    source_created_at: float
    mem0_id: str


@dataclass(frozen=True)
class MemoryFactWrite:
    scope: str
    subject_id: str
    fact_key: str
    fact: str
    source_id: int
    source_quote: str
    source_message_id: int
    source_created_at: float
    mem0_id: str


# Изменяемый шанс случайного ответа (для команды /random)
random_reply_chance: int = DEFAULT_RANDOM_REPLY_CHANCE  # загружается из config/БД при старте

# Динамические наложения списков доступа поверх config.yaml (хранятся в runtime_settings).
allowed_users_extra: set[int] = set()
allowed_users_revoked: set[int] = set()
allowed_groups_extra: set[int] = set()
allowed_groups_revoked: set[int] = set()


def record_group_activity(chat_id: int) -> int:
    """Регистрирует групповую активность и возвращает token этой активности."""
    token = group_activity_versions.get(chat_id, 0) + 1
    group_activity_versions[chat_id] = token
    return token


def is_latest_group_activity(chat_id: int, token: int | None) -> bool:
    """True, если после token в группе не было новой наблюдаемой активности."""
    return token is not None and group_activity_versions.get(chat_id) == token


def mark_bot_present(chat_id: int, *, now: float | None = None) -> None:
    """Начинает или продлевает окно присутствия после успешного ответа на пинг."""
    bot_presence_started_at[chat_id] = time.monotonic() if now is None else now


def get_bot_presence_age(chat_id: int, *, now: float | None = None) -> float | None:
    """Возвращает возраст текущего runtime-окна присутствия в секундах."""
    started_at = bot_presence_started_at.get(chat_id)
    if started_at is None:
        return None
    current = time.monotonic() if now is None else now
    return max(0.0, current - started_at)

# Последнее известное количество токенов для чата (из API)
chat_tokens: dict[str, int] = {}

# Счётчик количества вызовов API для каждого ключа
api_call_count: dict[str, int] = {}

# Буфер сообщений для склеивания (debounce)
# Формат: { "chat_id_user_id": { "messages": [...], "task": asyncio.Task } }
message_buffer: dict[str, dict[str, Any]] = {}

# Кэш описаний медиа: file_unique_id -> описание от vision-модели.
# Позволяет не анализировать повторно одно и то же изображение/стикер заново.
MEDIA_CACHE_MAX = 500
media_description_cache: "OrderedDict[str, str]" = OrderedDict()


def get_cached_media_description(file_unique_id: str) -> str | None:
    """Возвращает закэшированное описание медиа или None."""
    if not file_unique_id:
        return None
    desc = media_description_cache.get(file_unique_id)
    if desc is not None:
        media_description_cache.move_to_end(file_unique_id)  # LRU: освежаем
    return desc


def cache_media_description(file_unique_id: str, description: str) -> None:
    """Кэширует описание медиа с ограничением размера (LRU)."""
    if not file_unique_id or not description:
        return
    media_description_cache[file_unique_id] = description
    media_description_cache.move_to_end(file_unique_id)
    while len(media_description_cache) > MEDIA_CACHE_MAX:
        media_description_cache.popitem(last=False)


def get_sticker_description(file_unique_id: str) -> str | None:
    """Return a cached sticker description from RAM or persistent SQLite cache."""
    if not file_unique_id:
        return None
    cached = get_cached_media_description(file_unique_id)
    if cached is not None:
        return cached
    try:
        rows = _db_execute(
            "SELECT description FROM sticker_descriptions WHERE file_unique_id = ?",
            (file_unique_id,),
            fetch=True,
        )
    except sqlite3.OperationalError:
        return None
    if not rows or not rows[0][0]:
        return None
    description = str(rows[0][0])
    cache_media_description(file_unique_id, description)
    return description


def cache_sticker_description(
    file_unique_id: str,
    description: str,
    *,
    emoji: str = "",
) -> None:
    """Persist a sticker description in both RAM LRU and SQLite."""
    if not file_unique_id or not description:
        return
    cache_media_description(file_unique_id, description)
    now = time.time()
    try:
        _db_execute(
            "INSERT INTO sticker_descriptions "
            "(file_unique_id, emoji, description, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(file_unique_id) DO UPDATE SET "
            "emoji = CASE WHEN excluded.emoji != '' THEN excluded.emoji ELSE sticker_descriptions.emoji END, "
            "description = excluded.description, "
            "updated_at = excluded.updated_at",
            (file_unique_id, emoji or "", description, now, now),
        )
    except sqlite3.OperationalError:
        pass


# LRU-кэш сырых изображений (base64 + mime) для нативного vision чат-модели.
# Позволяет не хранить тяжёлый base64 в SQLite histories и не мутировать префикс до суммаризации.
MEDIA_IMAGE_CACHE_MAX = 500
media_image_cache: "OrderedDict[str, tuple[str, str]]" = OrderedDict()


def get_cached_media_image(file_unique_id: str) -> tuple[str, str] | None:
    """Возвращает (base64_str, mime_type) из LRU-кэша или None."""
    if not file_unique_id:
        return None
    item = media_image_cache.get(file_unique_id)
    if item is not None:
        media_image_cache.move_to_end(file_unique_id)
    return item


def cache_media_image(file_unique_id: str, b64_data: str, mime: str) -> None:
    """Кэширует изображение (base64, mime) с ограничением размера (LRU)."""
    if not file_unique_id or not b64_data or not mime:
        return
    media_image_cache[file_unique_id] = (b64_data, mime)
    media_image_cache.move_to_end(file_unique_id)
    while len(media_image_cache) > MEDIA_IMAGE_CACHE_MAX:
        media_image_cache.popitem(last=False)

# Последнее время активности чата (для очистки старых данных)
last_activity: dict[str, float] = {}

# Блокировки для предотвращения race conditions
_history_locks: dict[str, asyncio.Lock] = {}
_turn_locks: dict[str, asyncio.Lock] = {}
_buffer_lock: asyncio.Lock = asyncio.Lock()

def get_history_key(chat_id: int, is_private: bool, user_id: int | None = None) -> str:
    if is_private:
        return f"private_{user_id}"
    return f"group_{chat_id}"

def get_history_lock(key: str) -> asyncio.Lock:
    """Получает или создаёт блокировку для конкретного ключа истории."""
    if key not in _history_locks:
        _history_locks[key] = asyncio.Lock()
    return _history_locks[key]


def get_turn_lock(key: str) -> asyncio.Lock:
    """Сериализует полный ход одного чата: user -> LLM/tools -> assistant."""
    if key not in _turn_locks:
        _turn_locks[key] = asyncio.Lock()
    return _turn_locks[key]

def touch_activity(key: str):
    """Обновляет время последней активности для чата."""
    last_activity[key] = time.time()

def _has_pending_buffer(key: str) -> bool:
    """True, если у чата есть невыгруженный debounce- или album-буфер."""
    if key.startswith("group_"):
        chat_id_str = key[len("group_"):]
        if not chat_id_str:
            return False
        prefix = f"{chat_id_str}_"
        if any(buffer_key.startswith(prefix) for buffer_key in message_buffer):
            return True
        media_handlers = sys.modules.get("berangaria.chat.media_handlers")
        album_buf = getattr(media_handlers, "album_buffer", None) if media_handlers else None
        return bool(album_buf and any(album_key.startswith(prefix) for album_key in album_buf))

    if key.startswith("private_"):
        user_id_str = key[len("private_"):]
        if not user_id_str:
            return False
        exact = f"{user_id_str}_{user_id_str}"
        if exact in message_buffer:
            return True
        album_prefix = f"{exact}_"
        media_handlers = sys.modules.get("berangaria.chat.media_handlers")
        album_buf = getattr(media_handlers, "album_buffer", None) if media_handlers else None
        return bool(
            album_buf and any(album_key.startswith(album_prefix) for album_key in album_buf)
        )

    return False


async def cleanup_old_chats(max_age_hours: int = 72) -> int:
    """
    Удаляет данные чатов, неактивных более max_age_hours часов.
    Предотвращает утечку памяти для редко используемых чатов.

    Соблюдает инварианты блокировок и персистентности: берёт turn-lock, затем
    history-lock, перепроверяет активность и буферы после захвата, сначала
    удаляет запись из SQLite и чистит RAM только при подтверждённом удалении.
    Объекты блокировок не удаляются, чтобы исключить split-lock гонку.
    """
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    candidate_keys = [
        key
        for key, last_time in list(last_activity.items())
        if current_time - last_time > max_age_seconds
    ]

    removed = 0
    for key in candidate_keys:
        existing_turn_lock = _turn_locks.get(key)
        existing_history_lock = _history_locks.get(key)
        if (existing_turn_lock is not None and existing_turn_lock.locked()) or (
            existing_history_lock is not None and existing_history_lock.locked()
        ):
            continue
        if _has_pending_buffer(key):
            continue

        turn_lock = get_turn_lock(key)
        async with turn_lock:
            if _has_pending_buffer(key):
                continue
            history_lock = get_history_lock(key)
            if history_lock.locked():
                continue
            async with history_lock:
                last_time = last_activity.get(key)
                if last_time is None or time.time() - last_time <= max_age_seconds:
                    continue
                if _has_pending_buffer(key):
                    continue
                if not delete_history(key):
                    continue
                histories.pop(key, None)
                chat_tokens.pop(key, None)
                api_call_count.pop(key, None)
                last_activity.pop(key, None)
                if key.startswith("group_"):
                    try:
                        group_chat_id = int(key[len("group_"):])
                    except ValueError:
                        group_chat_id = None
                    if group_chat_id is not None:
                        random_reply_cooldown.pop(group_chat_id, None)
                        group_activity_versions.pop(group_chat_id, None)
                        bot_presence_started_at.pop(group_chat_id, None)
                removed += 1

    return removed


# ========================================
# 💾 ПЕРСИСТЕНТНОСТЬ (SQLite)
# ========================================
# Хранит историю диалогов и runtime-настройки на диске, чтобы рестарт/деплой
# не стирал контекст и изменения команд управления.
DB_PATH = project_path(os.environ.get("BOT_DB_PATH") or "bot_state.db")
_SQLITE_TIMEOUT_SECONDS = 5.0


def _connect() -> sqlite3.Connection:
    """Open bot_state.db without waiting forever on a lock or stalled disk."""
    conn = sqlite3.connect(DB_PATH, timeout=_SQLITE_TIMEOUT_SECONDS)
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _db_execute(
    query: str,
    params: Sequence[Any] = (),
    fetch: bool = False,
) -> list[tuple[Any, ...]] | None:
    """Выполняет запрос с гарантированным закрытием соединения. Возвращает строки при fetch=True."""
    conn = _connect()
    try:
        cur = conn.execute(query, params)
        rows = cur.fetchall() if fetch else None
        conn.commit()
        return rows
    finally:
        conn.close()


def init_db() -> None:
    """Создаёт таблицы истории и runtime-настроек, если их ещё нет."""
    try:
        _db_execute(
            "CREATE TABLE IF NOT EXISTS histories ("
            "key TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        _db_execute(
            "CREATE TABLE IF NOT EXISTS runtime_settings ("
            "key TEXT PRIMARY KEY, "
            "value TEXT NOT NULL, "
            "updated_at REAL NOT NULL)"
        )
        _db_execute(
            "CREATE TABLE IF NOT EXISTS memory_sources ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "scope TEXT NOT NULL, "
            "author_id TEXT NOT NULL, "
            "author_name TEXT NOT NULL, "
            "message_id INTEGER NOT NULL, "
            "created_at REAL NOT NULL, "
            "text TEXT NOT NULL, "
            "context_text TEXT NOT NULL DEFAULT '', "
            "status TEXT NOT NULL DEFAULT 'pending', "
            "attempts INTEGER NOT NULL DEFAULT 0, "
            "last_error TEXT, "
            "next_attempt_at REAL NOT NULL DEFAULT 0, "
            "needs_reconcile INTEGER NOT NULL DEFAULT 0, "
            "queued_at REAL NOT NULL, "
            "updated_at REAL NOT NULL)"
        )
        _source_cols = {
            str(col[1])
            for col in (_db_execute("PRAGMA table_info(memory_sources)", fetch=True) or [])
        }
        if "context_text" not in _source_cols:
            _db_execute(
                "ALTER TABLE memory_sources "
                "ADD COLUMN context_text TEXT NOT NULL DEFAULT ''"
            )
        if "next_attempt_at" not in _source_cols:
            _db_execute(
                "ALTER TABLE memory_sources "
                "ADD COLUMN next_attempt_at REAL NOT NULL DEFAULT 0"
            )
        if "needs_reconcile" not in _source_cols:
            _db_execute(
                "ALTER TABLE memory_sources "
                "ADD COLUMN needs_reconcile INTEGER NOT NULL DEFAULT 0"
            )
        _db_execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_sources_status "
            "ON memory_sources(status, id)"
        )
        # Гейт «ждущий источник блокирует более новые» проверяется в пределах
        # одной области (см. claim_memory_sources), поэтому нужен scope-первый ключ.
        _db_execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_sources_scope_status "
            "ON memory_sources(scope, status, id)"
        )
        _db_execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_sources_scope_message "
            "ON memory_sources(scope, message_id)"
        )
        _db_execute(
            "CREATE TABLE IF NOT EXISTS memory_facts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "scope TEXT NOT NULL, "
            "subject_id TEXT NOT NULL, "
            "fact_key TEXT NOT NULL, "
            "fact TEXT NOT NULL, "
            "source_id INTEGER NOT NULL, "
            "source_quote TEXT NOT NULL, "
            "source_message_id INTEGER NOT NULL, "
            "source_created_at REAL NOT NULL, "
            "mem0_id TEXT NOT NULL, "
            "created_at REAL NOT NULL, "
            "updated_at REAL NOT NULL, "
            "UNIQUE(scope, subject_id, fact_key))"
        )
        _db_execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_facts_scope "
            "ON memory_facts(scope, subject_id)"
        )
        _db_execute(
            "CREATE TABLE IF NOT EXISTS sticker_descriptions ("
            "file_unique_id TEXT PRIMARY KEY, "
            "emoji TEXT NOT NULL DEFAULT '', "
            "description TEXT NOT NULL, "
            "created_at REAL NOT NULL, "
            "updated_at REAL NOT NULL)"
        )
        _db_execute(
            "CREATE TABLE IF NOT EXISTS learned_stickers ("
            "file_unique_id TEXT PRIMARY KEY, "
            "filename TEXT NOT NULL UNIQUE, "
            "file_id TEXT NOT NULL, "
            "set_name TEXT NOT NULL DEFAULT '', "
            "emoji TEXT NOT NULL DEFAULT '', "
            "record_json TEXT NOT NULL, "
            "added_by INTEGER, "
            "created_at REAL NOT NULL)"
        )
        _db_execute(
            "UPDATE memory_sources SET status='pending', needs_reconcile=1, "
            "next_attempt_at=0, updated_at=? "
            "WHERE status='processing'",
            (time.time(),),
        )
        _db_execute(
            "UPDATE memory_sources SET status='abandoned', text='', context_text='', "
            "last_error='turn interrupted before delivery', updated_at=? "
            "WHERE status='waiting'",
            (time.time(),),
        )
        # Analytics owns its schema but shares the same SQLite database.  The
        # local import avoids a module cycle: analytics writes through this
        # module so tests and BOT_DB_PATH overrides keep one source of truth.
        from berangaria.analytics import store as analytics_store

        analytics_store.init_schema()
    except Exception as e:
        logger.error(f"❌ Не удалось инициализировать БД {DB_PATH}: {e}")
        # SQLite is the authoritative store for history, runtime settings and
        # the fail-closed memory queue. Starting without its schema would make
        # the bot appear healthy while silently losing those guarantees.
        raise


def insert_memory_source(
    *,
    scope: str,
    author_id: str,
    author_name: str,
    message_id: int,
    created_at: float,
    text: str,
    status: str = "pending",
    context_text: str = "",
) -> int:
    """Долговечно ставит одно сообщение в очередь проверки памяти."""
    if status not in {"pending", "waiting"}:
        raise ValueError("некорректный статус нового источника памяти")
    now = time.time()
    conn = _connect()
    try:
        cur = conn.execute(
            "INSERT OR IGNORE INTO memory_sources "
            "(scope, author_id, author_name, message_id, created_at, text, context_text, "
            "status, attempts, queued_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (
                scope,
                author_id,
                author_name,
                message_id,
                created_at,
                text,
                (context_text or "")[:600],
                status,
                now,
                now,
            ),
        )
        if cur.rowcount == 0:
            row = conn.execute(
                "SELECT id FROM memory_sources WHERE scope=? AND message_id=?",
                (scope, message_id),
            ).fetchone()
            if row is None:
                raise RuntimeError("не удалось получить существующий источник памяти")
            conn.commit()
            return int(row[0])
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()



def update_memory_source_text(
    *,
    scope: str,
    message_id: int,
    text: str,
) -> bool:
    """Rewrite waiting/pending source text after a Telegram edit.

    Completed/processing/abandoned rows stay untouched so already-extracted
    facts are not rewritten out from under the worker.
    """
    clean = (text or "").strip()
    if not clean:
        return False
    conn = _connect()
    try:
        cur = conn.execute(
            "UPDATE memory_sources SET text=?, updated_at=? "
            "WHERE scope=? AND message_id=? AND status IN ('waiting', 'pending')",
            (clean, time.time(), scope, int(message_id)),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def abandon_memory_source_by_message(
    *,
    scope: str,
    message_id: int,
) -> bool:
    """Abandon a waiting/pending source when the Telegram message is deleted."""
    conn = _connect()
    try:
        cur = conn.execute(
            "UPDATE memory_sources SET status='abandoned', text='', context_text='', "
            "last_error='source message deleted before extraction', updated_at=? "
            "WHERE scope=? AND message_id=? AND status IN ('waiting', 'pending')",
            (time.time(), scope, int(message_id)),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def release_memory_sources(source_ids: list[int]) -> int:
    """Делает источники доступными worker после завершения Telegram-хода."""
    ids = [int(source_id) for source_id in source_ids if source_id is not None]
    if not ids:
        return 0
    conn = _connect()
    try:
        cur = conn.executemany(
            "UPDATE memory_sources SET status='pending', updated_at=? "
            "WHERE id=? AND status='waiting'",
            [(time.time(), source_id) for source_id in ids],
        )
        conn.commit()
        return max(cur.rowcount, 0)
    finally:
        conn.close()


def abandon_memory_sources(source_ids: list[int]) -> int:
    """Хоронит источники хода, который не дошёл до подтверждённой доставки.

    Недоставленный ход не должен порождать память, поэтому источники НЕ
    возвращаются в 'pending'. Но и оставлять их в 'waiting' нельзя: такой
    источник блокирует FIFO своей области до перезапуска процесса. Сырой текст
    стирается — как в восстановлении при старте (init_db).
    """
    ids = [int(source_id) for source_id in source_ids if source_id is not None]
    if not ids:
        return 0
    conn = _connect()
    try:
        cur = conn.executemany(
            "UPDATE memory_sources SET status='abandoned', text='', context_text='', "
            "last_error='turn failed before delivery', updated_at=? "
            "WHERE id=? AND status='waiting'",
            [(time.time(), source_id) for source_id in ids],
        )
        conn.commit()
        return max(cur.rowcount, 0)
    finally:
        conn.close()


def prune_memory_sources(max_age_seconds: float) -> int:
    """Удаляет давно завершённые строки очереди источников.

    Строка живёт на каждое непустое сообщение и не удаляется никогда: у
    терминальных статусов только обнуляется текст. На смонтированном /data это
    неограниченный рост. `dead` не трогаем — это единственный форензик-след
    того, почему источник не стал памятью.

    Окно должно быть заведомо больше срока, в течение которого INSERT OR IGNORE
    ещё защищает от повторной постановки того же message_id.
    """
    if max_age_seconds <= 0:
        return 0
    cutoff = time.time() - max_age_seconds
    conn = _connect()
    try:
        cur = conn.execute(
            "DELETE FROM memory_sources "
            "WHERE status IN ('completed', 'abandoned') AND updated_at < ?",
            (cutoff,),
        )
        conn.commit()
        return max(cur.rowcount, 0)
    finally:
        conn.close()


def reap_stale_waiting_sources(max_age_seconds: float) -> int:
    """Подстраховка: хоронит 'waiting', зависшие дольше любого разумного хода.

    Ход не может длиться дольше debounce + retry-бюджета LLM, поэтому всё, что
    висит существенно дольше, — след процесса, умершего между постановкой в
    очередь и доставкой, или пути отказа без компенсации.
    """
    if max_age_seconds <= 0:
        return 0
    now = time.time()
    conn = _connect()
    try:
        cur = conn.execute(
            "UPDATE memory_sources SET status='abandoned', text='', context_text='', "
            "last_error='turn abandoned: waiting past deadline', updated_at=? "
            "WHERE status='waiting' AND updated_at < ?",
            (now, now - max_age_seconds),
        )
        conn.commit()
        return max(cur.rowcount, 0)
    finally:
        conn.close()


def _memory_source_from_row(row: tuple[Any, ...]) -> MemorySourceRecord:
    return MemorySourceRecord(
        id=int(row[0]),
        scope=str(row[1]),
        author_id=str(row[2]),
        author_name=str(row[3]),
        message_id=int(row[4]),
        created_at=float(row[5]),
        text=str(row[6]),
        status=str(row[7]),
        attempts=int(row[8]),
        last_error=row[9],
        context_text=str(row[10]) if len(row) > 10 and row[10] is not None else "",
        next_attempt_at=float(row[11]) if len(row) > 11 and row[11] is not None else 0.0,
        needs_reconcile=bool(row[12]) if len(row) > 12 and row[12] is not None else False,
    )


def compute_memory_retry_delay(attempts: int) -> float:
    """Возвращает экспоненциальный backoff (секунды) для повторной попытки."""
    if MEMORY_RETRY_BASE_DELAY_SECONDS <= 0 or MEMORY_RETRY_MAX_DELAY_SECONDS <= 0:
        return 0.0
    exponent = min(max(int(attempts) - 1, 0), 20)
    return min(
        float(MEMORY_RETRY_MAX_DELAY_SECONDS),
        float(MEMORY_RETRY_BASE_DELAY_SECONDS) * (2**exponent),
    )


def list_memory_sources(status: str | None = None) -> list[MemorySourceRecord]:
    """Возвращает сообщения очереди в исходном порядке."""
    query = (
        "SELECT id, scope, author_id, author_name, message_id, created_at, text, "
        "status, attempts, last_error, context_text, next_attempt_at, needs_reconcile "
        "FROM memory_sources"
    )
    params: tuple[Any, ...] = ()
    if status is not None:
        query += " WHERE status=?"
        params = (status,)
    query += " ORDER BY id"
    rows = _db_execute(query, params, fetch=True) or []
    return [_memory_source_from_row(row) for row in rows]


def claim_memory_sources(
    limit: int,
    *,
    exclude_scopes: Collection[str] = (),
    now: float | None = None,
    ignore_backoff: bool = False,
) -> list[MemorySourceRecord]:
    """Атомарно забирает FIFO-порцию pending-сообщений на обработку."""
    bounded_limit = max(1, min(int(limit), 100))
    current_time = time.time() if now is None else float(now)
    excluded_json = json.dumps(sorted({str(scope) for scope in exclude_scopes if scope}))
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        # Незавершённый источник ('waiting', 'processing' или отложенный на backoff
        # 'pending') блокирует более новые ТОЛЬКО в своей области памяти: порядок
        # важен из-за перезаписи факта (memory_facts уникален по scope+subject_id+fact_key),
        # а между областями конфликта нет.
        if ignore_backoff:
            rows = conn.execute(
                "SELECT id, scope, author_id, author_name, message_id, created_at, text, "
                "status, attempts, last_error, context_text, next_attempt_at, needs_reconcile "
                "FROM memory_sources AS s "
                "WHERE s.status='pending' "
                "  AND (? = '[]' OR s.scope NOT IN (SELECT value FROM json_each(?))) "
                "  AND NOT EXISTS ("
                "    SELECT 1 FROM memory_sources AS w "
                "    WHERE w.scope=s.scope AND w.id<s.id "
                "      AND w.status IN ('waiting', 'processing')"
                "  ) ORDER BY s.id LIMIT ?",
                (excluded_json, excluded_json, bounded_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, scope, author_id, author_name, message_id, created_at, text, "
                "status, attempts, last_error, context_text, next_attempt_at, needs_reconcile "
                "FROM memory_sources AS s "
                "WHERE s.status='pending' "
                "  AND s.next_attempt_at<=? "
                "  AND (? = '[]' OR s.scope NOT IN (SELECT value FROM json_each(?))) "
                "  AND NOT EXISTS ("
                "    SELECT 1 FROM memory_sources AS w "
                "    WHERE w.scope=s.scope AND w.id<s.id "
                "      AND ("
                "        w.status IN ('waiting', 'processing') "
                "        OR (w.status='pending' AND w.next_attempt_at>?)"
                "      )"
                "  ) ORDER BY s.id LIMIT ?",
                (
                    current_time,
                    excluded_json,
                    excluded_json,
                    current_time,
                    bounded_limit,
                ),
            ).fetchall()
        for row in rows:
            conn.execute(
                "UPDATE memory_sources SET status='processing', attempts=attempts+1, "
                "updated_at=? WHERE id=? AND status='pending'",
                (current_time, row[0]),
            )
        conn.commit()
        return [
            replace(
                _memory_source_from_row(row),
                status="processing",
                attempts=int(row[8]) + 1,
            )
            for row in rows
        ]
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def complete_memory_source(source_id: int) -> None:
    """Помечает сообщение обработанным и удаляет полный сырой текст."""
    _db_execute(
        "UPDATE memory_sources SET status='completed', text='', context_text='', "
        "last_error=NULL, next_attempt_at=0, needs_reconcile=0, updated_at=? WHERE id=?",
        (time.time(), source_id),
    )


def requeue_cancelled_memory_source(
    source_id: int,
    *,
    needs_reconcile: bool = False,
    now: float | None = None,
) -> bool:
    """Возвращает прерванный при отмене источник в pending без расхода попытки."""
    current_time = time.time() if now is None else float(now)
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "UPDATE memory_sources "
            "SET status='pending', "
            "    attempts=CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END, "
            "    next_attempt_at=0, "
            "    needs_reconcile=?, "
            "    updated_at=? "
            "WHERE id=? AND status='processing'",
            (1 if needs_reconcile else 0, current_time, source_id),
        )
        conn.commit()
        return cur.rowcount > 0
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fail_memory_source(
    source_id: int,
    error: str,
    *,
    allow_dead_letter: bool = True,
    needs_reconcile: bool = False,
    retry_delay_seconds: float | None = None,
    now: float | None = None,
) -> bool:
    """Возвращает сообщение в очередь с backoff или переводит в dead-letter.

    Возвращает True, если достигнут терминальный лимит попыток и переход в
    dead-letter разрешён (Mem0 подтверждённо чист).
    """
    current_time = time.time() if now is None else float(now)
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT attempts FROM memory_sources WHERE id=?",
            (source_id,),
        ).fetchone()
        attempts = int(row[0]) if row else MEMORY_SOURCE_MAX_ATTEMPTS
        terminal = bool(allow_dead_letter) and attempts >= MEMORY_SOURCE_MAX_ATTEMPTS
        if terminal:
            conn.execute(
                "UPDATE memory_sources SET status='dead', last_error=?, updated_at=?, "
                "text='', context_text='', next_attempt_at=0, needs_reconcile=0 "
                "WHERE id=?",
                (str(error)[:500], current_time, source_id),
            )
        else:
            delay = (
                compute_memory_retry_delay(attempts)
                if retry_delay_seconds is None
                else max(0.0, float(retry_delay_seconds))
            )
            conn.execute(
                "UPDATE memory_sources SET status='pending', last_error=?, updated_at=?, "
                "next_attempt_at=?, needs_reconcile=? WHERE id=?",
                (
                    str(error)[:500],
                    current_time,
                    current_time + delay,
                    1 if needs_reconcile else 0,
                    source_id,
                ),
            )
        conn.commit()
        return terminal
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _memory_fact_from_row(row: tuple[Any, ...]) -> MemoryFactRecord:
    return MemoryFactRecord(
        id=int(row[0]),
        scope=str(row[1]),
        subject_id=str(row[2]),
        fact_key=str(row[3]),
        fact=str(row[4]),
        source_id=int(row[5]),
        source_quote=str(row[6]),
        source_message_id=int(row[7]),
        source_created_at=float(row[8]),
        mem0_id=str(row[9]),
    )


def get_memory_fact(scope: str, subject_id: str, fact_key: str) -> MemoryFactRecord | None:
    rows = _db_execute(
        "SELECT id, scope, subject_id, fact_key, fact, source_id, source_quote, "
        "source_message_id, source_created_at, mem0_id FROM memory_facts "
        "WHERE scope=? AND subject_id=? AND fact_key=?",
        (scope, subject_id, fact_key),
        fetch=True,
    ) or []
    return _memory_fact_from_row(rows[0]) if rows else None


def upsert_memory_fact(
    *,
    scope: str,
    subject_id: str,
    fact_key: str,
    fact: str,
    source_id: int,
    source_quote: str,
    source_message_id: int,
    source_created_at: float,
    mem0_id: str,
) -> MemoryFactRecord | None:
    """Сохраняет provenance одобренного факта и возвращает прежнюю запись."""
    previous = get_memory_fact(scope, subject_id, fact_key)
    commit_memory_facts(
        [
            MemoryFactWrite(
                scope=scope,
                subject_id=subject_id,
                fact_key=fact_key,
                fact=fact,
                source_id=source_id,
                source_quote=source_quote,
                source_message_id=source_message_id,
                source_created_at=source_created_at,
                mem0_id=mem0_id,
            )
        ]
    )
    return previous


def commit_memory_facts(
    writes: list[MemoryFactWrite], *, complete_source_id: int | None = None
) -> None:
    """Атомарно публикует все одобренные факты одного сообщения-источника."""
    if not writes:
        return
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        now = time.time()
        for write in writes:
            conn.execute(
                "INSERT INTO memory_facts "
                "(scope, subject_id, fact_key, fact, source_id, source_quote, "
                "source_message_id, source_created_at, mem0_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(scope, subject_id, fact_key) DO UPDATE SET "
                "fact=excluded.fact, source_id=excluded.source_id, "
                "source_quote=excluded.source_quote, "
                "source_message_id=excluded.source_message_id, "
                "source_created_at=excluded.source_created_at, "
                "mem0_id=excluded.mem0_id, updated_at=excluded.updated_at",
                (
                    write.scope,
                    write.subject_id,
                    write.fact_key,
                    write.fact,
                    write.source_id,
                    write.source_quote,
                    write.source_message_id,
                    write.source_created_at,
                    write.mem0_id,
                    now,
                    now,
                ),
            )
        if complete_source_id is not None:
            conn.execute(
                "UPDATE memory_sources SET status='completed', text='', context_text='', "
                "last_error=NULL, next_attempt_at=0, needs_reconcile=0, updated_at=? WHERE id=?",
                (now, complete_source_id),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_memory_facts(scope: str | None = None) -> list[MemoryFactRecord]:
    query = (
        "SELECT id, scope, subject_id, fact_key, fact, source_id, source_quote, "
        "source_message_id, source_created_at, mem0_id FROM memory_facts"
    )
    params: tuple[Any, ...] = ()
    if scope is not None:
        query += " WHERE scope=?"
        params = (scope,)
    query += " ORDER BY id"
    rows = _db_execute(query, params, fetch=True) or []
    return [_memory_fact_from_row(row) for row in rows]


def get_memory_queue_summary() -> dict[str, int]:
    """Return memory queue status counts and total approved facts in one query."""
    empty = {
        "waiting": 0,
        "pending": 0,
        "processing": 0,
        "dead": 0,
        "needs_reconcile": 0,
        "total_facts": 0,
    }
    try:
        rows = _db_execute(
            "SELECT "
            "  COALESCE(SUM(CASE WHEN status = 'waiting' THEN 1 ELSE 0 END), 0), "
            "  COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0), "
            "  COALESCE(SUM(CASE WHEN status = 'processing' THEN 1 ELSE 0 END), 0), "
            "  COALESCE(SUM(CASE WHEN status = 'dead' THEN 1 ELSE 0 END), 0), "
            "  COALESCE(SUM(CASE WHEN needs_reconcile != 0 "
            "    AND status IN ('waiting', 'pending', 'processing') THEN 1 ELSE 0 END), 0), "
            "  (SELECT COUNT(*) FROM memory_facts) "
            "FROM memory_sources",
            fetch=True,
        )
    except sqlite3.Error as exc:
        logger.warning("⚠️ Не удалось получить сводку очереди памяти: %s", exc)
        return empty
    if not rows:
        return empty
    waiting, pending, processing, dead, needs_reconcile, total_facts = rows[0]
    return {
        "waiting": int(waiting or 0),
        "pending": int(pending or 0),
        "processing": int(processing or 0),
        "dead": int(dead or 0),
        "needs_reconcile": int(needs_reconcile or 0),
        "total_facts": int(total_facts or 0),
    }


def _validate_telegram_id(value: Any, name: str) -> int:
    """Validate a Telegram user or chat ID (strict int, rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} должен быть целым числом")
    return value


def upsert_learned_sticker(
    record: dict[str, Any],
    *,
    added_by: int | None = None,
) -> bool:
    """Insert or update a learned Telegram sticker record in SQLite.

    Returns ``True`` when the write commits durably and ``False`` on invalid
    input or SQLite error (e.g. a ``filename`` conflict across distinct
    ``file_unique_id`` values).
    """
    if not isinstance(record, dict):
        return False
    file_unique_id = str(record.get("file_unique_id") or "").strip()
    file_id = str(record.get("file_id") or "").strip()
    filename = str(record.get("filename") or "").strip()
    if not file_unique_id or not file_id:
        return False
    if not filename:
        filename = f"tg_{file_unique_id}.webp"

    set_name = str(record.get("set_name") or "").strip()
    emoji = str(record.get("emoji") or "").strip()
    added_by_id = (
        _validate_telegram_id(added_by, "added_by")
        if added_by is not None
        else None
    )

    normalized = dict(record)
    normalized["file_unique_id"] = file_unique_id
    normalized["filename"] = filename
    normalized["file_id"] = file_id
    normalized["set_name"] = set_name
    normalized["emoji"] = emoji

    try:
        record_json = json.dumps(normalized, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "⚠️ Не удалось сериализовать learned_sticker '%s': %s",
            file_unique_id,
            exc,
        )
        return False

    now = time.time()
    try:
        _db_execute(
            "INSERT INTO learned_stickers "
            "(file_unique_id, filename, file_id, set_name, emoji, "
            "record_json, added_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(file_unique_id) DO UPDATE SET "
            "filename = excluded.filename, "
            "file_id = excluded.file_id, "
            "set_name = excluded.set_name, "
            "emoji = excluded.emoji, "
            "record_json = excluded.record_json, "
            "added_by = COALESCE(excluded.added_by, learned_stickers.added_by)",
            (
                file_unique_id,
                filename,
                file_id,
                set_name,
                emoji,
                record_json,
                added_by_id,
                now,
            ),
        )
        return True
    except sqlite3.Error as exc:
        logger.warning(
            "⚠️ Не удалось сохранить learned_sticker '%s': %s",
            file_unique_id,
            exc,
        )
        return False


def list_learned_stickers() -> list[dict[str, Any]]:
    """Return learned sticker records from SQLite, safely skipping corrupt JSON.

    Always preserves the latest ``file_id`` and metadata columns from the row.
    """
    try:
        rows = _db_execute(
            "SELECT file_unique_id, filename, file_id, set_name, emoji, record_json "
            "FROM learned_stickers ORDER BY created_at ASC, file_unique_id ASC",
            fetch=True,
        ) or []
    except sqlite3.Error as exc:
        logger.warning("⚠️ Не удалось прочитать learned_stickers: %s", exc)
        return []

    records: list[dict[str, Any]] = []
    for file_unique_id, filename, file_id, set_name, emoji, record_json in rows:
        try:
            parsed = json.loads(record_json)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "⚠️ Пропущена битая запись learned_stickers '%s': %s",
                file_unique_id,
                exc,
            )
            continue
        if not isinstance(parsed, dict):
            logger.warning(
                "⚠️ Пропущена не-объектная запись learned_stickers '%s'",
                file_unique_id,
            )
            continue
        item = dict(parsed)
        item["file_unique_id"] = str(file_unique_id)
        item["filename"] = str(filename)
        item["file_id"] = str(file_id)
        item["set_name"] = str(set_name or "")
        item["emoji"] = str(emoji or "")
        records.append(item)
    return records


def count_learned_stickers() -> int:
    """Return the count of learned stickers persisted in SQLite."""
    try:
        rows = _db_execute("SELECT COUNT(*) FROM learned_stickers", fetch=True)
    except sqlite3.Error as exc:
        logger.warning("⚠️ Не удалось посчитать learned_stickers: %s", exc)
        return 0
    if not rows or rows[0][0] is None:
        return 0
    return int(rows[0][0])


def delete_learned_sticker(file_unique_id: str) -> bool:
    """Delete a learned sticker by ``file_unique_id``. Returns True if a row was deleted."""
    uid = str(file_unique_id or "").strip()
    if not uid:
        return False
    conn = _connect()
    try:
        cur = conn.execute(
            "DELETE FROM learned_stickers WHERE file_unique_id = ?",
            (uid,),
        )
        conn.commit()
        return cur.rowcount > 0
    except sqlite3.Error as exc:
        logger.warning("⚠️ Не удалось удалить learned_sticker '%s': %s", uid, exc)
        return False
    finally:
        conn.close()


def validate_random_reply_chance(value: Any) -> int:
    """Возвращает валидный шанс случайного ответа или бросает ValueError."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("random_reply_chance должен быть целым числом")
    if not 0 <= value <= 100:
        raise ValueError("random_reply_chance должен быть от 0 до 100")
    return value


def _load_runtime_setting(key: RuntimeSettingKey) -> Any | None:
    rows = _db_execute(
        "SELECT value FROM runtime_settings WHERE key=?",
        (key.value,),
        fetch=True,
    )
    if not rows:
        return None
    return json.loads(rows[0][0])


def _save_runtime_setting(key: RuntimeSettingKey, value: Any) -> None:
    data = json.dumps(value, ensure_ascii=False)
    _db_execute(
        "INSERT INTO runtime_settings(key, value, updated_at) VALUES(?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (key.value, data, time.time()),
    )


def _save_runtime_settings(items: Mapping[RuntimeSettingKey, Any]) -> None:
    """Persist multiple runtime_settings keys atomically in one SQLite transaction."""
    if not items:
        return
    now = time.time()
    rows = [
        (key.value, json.dumps(value, ensure_ascii=False), now)
        for key, value in items.items()
    ]
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany(
            "INSERT INTO runtime_settings(key, value, updated_at) VALUES(?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            rows,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _parse_stored_id_set(raw: Any, key: RuntimeSettingKey) -> set[int]:
    if raw is None:
        return set()
    if not isinstance(raw, list):
        raise ValueError(f"{key.value} должен быть списком целых чисел")
    parsed: set[int] = set()
    for item in raw:
        parsed.add(_validate_telegram_id(item, key.value))
    return parsed


def _load_allowlist_set(key: RuntimeSettingKey) -> set[int]:
    try:
        stored = _load_runtime_setting(key)
        return _parse_stored_id_set(stored, key)
    except Exception as exc:
        logger.warning(
            "⚠️ Не удалось загрузить runtime-настройку %s: %s; использую пустой список",
            key.value,
            exc,
        )
        return set()


def reset_runtime_settings() -> None:
    """Reset in-memory runtime settings and allowlist overlays to clean defaults."""
    global random_reply_chance
    random_reply_chance = DEFAULT_RANDOM_REPLY_CHANCE
    allowed_users_extra.clear()
    allowed_users_revoked.clear()
    allowed_groups_extra.clear()
    allowed_groups_revoked.clear()


def load_runtime_settings(default_random_reply_chance: int) -> RuntimeSettings:
    """
    Загружает изменяемые настройки из БД.

    Если настройка ещё не сохранялась, берётся значение из config.yaml.
    """
    global random_reply_chance

    try:
        default_chance = validate_random_reply_chance(default_random_reply_chance)
    except ValueError as e:
        logger.warning(
            f"⚠️ Некорректный random_reply_chance в config.yaml: {e}; "
            f"использую {DEFAULT_RANDOM_REPLY_CHANCE}%"
        )
        default_chance = DEFAULT_RANDOM_REPLY_CHANCE

    chance = default_chance
    try:
        stored = _load_runtime_setting(RuntimeSettingKey.RANDOM_REPLY_CHANCE)
        if stored is not None:
            chance = validate_random_reply_chance(stored)
    except Exception as e:
        logger.warning(
            f"⚠️ Не удалось загрузить сохранённый шанс случайного ответа: {e}; "
            "использую config.yaml"
        )

    users_extra = _load_allowlist_set(RuntimeSettingKey.ALLOWED_USERS_EXTRA)
    users_revoked = _load_allowlist_set(RuntimeSettingKey.ALLOWED_USERS_REVOKED)
    groups_extra = _load_allowlist_set(RuntimeSettingKey.ALLOWED_GROUPS_EXTRA)
    groups_revoked = _load_allowlist_set(RuntimeSettingKey.ALLOWED_GROUPS_REVOKED)

    random_reply_chance = chance
    allowed_users_extra.clear()
    allowed_users_extra.update(users_extra)
    allowed_users_revoked.clear()
    allowed_users_revoked.update(users_revoked)
    allowed_groups_extra.clear()
    allowed_groups_extra.update(groups_extra)
    allowed_groups_revoked.clear()
    allowed_groups_revoked.update(groups_revoked)

    return RuntimeSettings(
        random_reply_chance=chance,
        allowed_users_extra=frozenset(allowed_users_extra),
        allowed_users_revoked=frozenset(allowed_users_revoked),
        allowed_groups_extra=frozenset(allowed_groups_extra),
        allowed_groups_revoked=frozenset(allowed_groups_revoked),
    )


def set_random_reply_chance(value: int) -> int:
    """Валидирует, применяет и сохраняет шанс случайного ответа."""
    global random_reply_chance

    chance = validate_random_reply_chance(value)
    _save_runtime_setting(RuntimeSettingKey.RANDOM_REPLY_CHANCE, chance)
    random_reply_chance = chance
    return chance


def get_effective_allowed_users(
    base_users: Iterable[int],
    owner_id: int | None = None,
) -> set[int]:
    """Return effective allowed users: (base | extra) - revoked, always including owner_id."""
    effective = {
        int(uid)
        for uid in base_users
        if isinstance(uid, int) and not isinstance(uid, bool)
    }
    effective |= allowed_users_extra
    effective -= allowed_users_revoked
    if owner_id is not None:
        effective.add(_validate_telegram_id(owner_id, "owner_id"))
    return effective


def get_effective_allowed_groups(base_groups: Iterable[int]) -> set[int]:
    """Return effective allowed group chat IDs: (base | extra) - revoked."""
    effective = {
        int(cid)
        for cid in base_groups
        if isinstance(cid, int) and not isinstance(cid, bool)
    }
    effective |= allowed_groups_extra
    effective -= allowed_groups_revoked
    return effective


def _persist_allowlist_pair(
    *,
    extra_key: RuntimeSettingKey,
    revoked_key: RuntimeSettingKey,
    extra_target: set[int],
    revoked_target: set[int],
    new_extra: set[int],
    new_revoked: set[int],
) -> bool:
    """Persist an allowlist extra/revoked pair atomically before mutating RAM."""
    try:
        _save_runtime_settings(
            {
                extra_key: sorted(new_extra),
                revoked_key: sorted(new_revoked),
            }
        )
    except Exception as exc:
        logger.warning(
            "⚠️ Не удалось сохранить runtime-список доступа (%s/%s): %s",
            extra_key.value,
            revoked_key.value,
            exc,
        )
        return False
    extra_target.clear()
    extra_target.update(new_extra)
    revoked_target.clear()
    revoked_target.update(new_revoked)
    return True


def allow_user(user_id: int) -> bool:
    """Persistently grant user access (adds to extra, removes from revoked).

    Write-through to SQLite ``runtime_settings`` before mutating RAM. Returns
    ``True`` once persisted, or ``False`` if the SQLite write fails.
    """
    uid = _validate_telegram_id(user_id, "user_id")
    return _persist_allowlist_pair(
        extra_key=RuntimeSettingKey.ALLOWED_USERS_EXTRA,
        revoked_key=RuntimeSettingKey.ALLOWED_USERS_REVOKED,
        extra_target=allowed_users_extra,
        revoked_target=allowed_users_revoked,
        new_extra=allowed_users_extra | {uid},
        new_revoked=allowed_users_revoked - {uid},
    )


def deny_user(user_id: int, *, owner_id: int | None = None) -> bool:
    """Persistently revoke user access (adds to revoked, removes from extra).

    Refuses to revoke ``owner_id`` (returning ``False`` without touching SQLite
    or RAM). Write-through to SQLite ``runtime_settings`` before mutating RAM;
    returns ``True`` once persisted, or ``False`` on refusal or SQLite error.
    """
    uid = _validate_telegram_id(user_id, "user_id")
    if owner_id is not None:
        oid = _validate_telegram_id(owner_id, "owner_id")
        if uid == oid:
            logger.warning("⚠️ Попытка отозвать доступ владельца (user_id=%s) отклонена", uid)
            return False
    return _persist_allowlist_pair(
        extra_key=RuntimeSettingKey.ALLOWED_USERS_EXTRA,
        revoked_key=RuntimeSettingKey.ALLOWED_USERS_REVOKED,
        extra_target=allowed_users_extra,
        revoked_target=allowed_users_revoked,
        new_extra=allowed_users_extra - {uid},
        new_revoked=allowed_users_revoked | {uid},
    )


def allow_group(chat_id: int) -> bool:
    """Persistently grant group chat access (adds to extra, removes from revoked).

    Write-through to SQLite ``runtime_settings`` before mutating RAM. Returns
    ``True`` once persisted, or ``False`` if the SQLite write fails.
    """
    cid = _validate_telegram_id(chat_id, "chat_id")
    return _persist_allowlist_pair(
        extra_key=RuntimeSettingKey.ALLOWED_GROUPS_EXTRA,
        revoked_key=RuntimeSettingKey.ALLOWED_GROUPS_REVOKED,
        extra_target=allowed_groups_extra,
        revoked_target=allowed_groups_revoked,
        new_extra=allowed_groups_extra | {cid},
        new_revoked=allowed_groups_revoked - {cid},
    )


def deny_group(chat_id: int) -> bool:
    """Persistently revoke group chat access (adds to revoked, removes from extra).

    Write-through to SQLite ``runtime_settings`` before mutating RAM. Returns
    ``True`` once persisted, or ``False`` if the SQLite write fails.
    """
    cid = _validate_telegram_id(chat_id, "chat_id")
    return _persist_allowlist_pair(
        extra_key=RuntimeSettingKey.ALLOWED_GROUPS_EXTRA,
        revoked_key=RuntimeSettingKey.ALLOWED_GROUPS_REVOKED,
        extra_target=allowed_groups_extra,
        revoked_target=allowed_groups_revoked,
        new_extra=allowed_groups_extra - {cid},
        new_revoked=allowed_groups_revoked | {cid},
    )


def get_allowlist_overrides() -> dict[str, list[int]]:
    """Return sorted copies of the 4 dynamic allowlist overlay sets."""
    return {
        "allowed_users_extra": sorted(allowed_users_extra),
        "allowed_users_revoked": sorted(allowed_users_revoked),
        "allowed_groups_extra": sorted(allowed_groups_extra),
        "allowed_groups_revoked": sorted(allowed_groups_revoked),
    }


def load_all_histories() -> int:
    """Загружает все истории из БД в память при старте. Возвращает количество чатов."""
    try:
        rows = _db_execute("SELECT key, data FROM histories", fetch=True)
    except Exception as e:
        logger.error(f"❌ Не удалось загрузить истории из БД: {e}")
        return 0

    loaded = 0
    now = time.time()
    for key, data in (rows or []):
        try:
            histories[key] = json.loads(data)
            last_activity[key] = now  # чтобы свежезагруженные не вычистились сразу
            loaded += 1
        except Exception as e:
            logger.warning(f"⚠️ Пропущена битая запись истории '{key}': {e}")
    return loaded


def save_history(key: str) -> bool:
    """Сохраняет (upsert) историю одного чата в БД. True — запись прошла."""
    try:
        data = json.dumps(histories.get(key, []), ensure_ascii=False)
        _db_execute(
            "INSERT INTO histories(key, data) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET data=excluded.data",
            (key, data),
        )
        return True
    except Exception as e:
        logger.warning(f"⚠️ Не удалось сохранить историю '{key}': {e}")
        return False


def delete_history(key: str) -> bool:
    """Удаляет историю чата из БД. True — удаление действительно дошло до диска.

    Возвращаемое значение обязано проверяться везде, где пользователю
    подтверждают очистку: сообщить «очищено» и оставить строку в SQLite значит
    вернуть весь диалог в промпт после ближайшего перезапуска.
    """
    try:
        _db_execute("DELETE FROM histories WHERE key=?", (key,))
        return True
    except Exception as e:
        logger.warning(f"⚠️ Не удалось удалить историю '{key}' из БД: {e}")
        return False
