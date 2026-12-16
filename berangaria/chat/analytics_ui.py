"""Telegram-native rendering for public chat stats and the owner dashboard."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from berangaria.analytics import store as analytics_store
from berangaria.config import BOT_TZ, TIMEZONE_NAME
from berangaria.core.polling_diagnostics import (
    STALE_POLL_EXIT_SECONDS,
    STALE_POLL_SECONDS,
)

PERIOD_LABELS = {
    "24h": "24 часа",
    "7d": "7 дней",
    "30d": "30 дней",
    "all": "всё время",
}
PAGE_LABELS = {
    "overview": "Обзор",
    "chats": "Чаты",
    "leaders": "Лидеры",
    "activity": "Активность",
    "errors": "Ошибки",
    "system": "Система",
}
_WEEKDAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")


def _name(value: str) -> str:
    return " ".join((value or "Без имени").split())[:40]


def _error_message(value: str, *, max_chars: int = 120) -> str:
    cleaned = " ".join((value or "").split())
    return cleaned[:max_chars] if cleaned else "(без описания)"


def _integer(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


def _cost(microusd: int) -> str:
    usd = int(microusd) / 1_000_000
    return f"${usd:.6f}" if usd < 0.01 else f"${usd:.4f}"


def _rank(rows: list[dict], *, cost: bool = False, empty: str = "пока пусто") -> str:
    if not rows:
        return f"  {empty}"
    lines = []
    for index, row in enumerate(rows, 1):
        value = _cost(row["value"]) if cost else _integer(row["value"])
        lines.append(f"  {index}. {_name(row['name'])} — {value}")
    return "\n".join(lines)


def _tracking_label(timestamp: float | None) -> str:
    if timestamp is None:
        return "Статистика начнёт собираться после обновления бота."
    local = datetime.fromtimestamp(timestamp, BOT_TZ)
    return f"Собирается с {local:%d.%m.%Y %H:%M} ({TIMEZONE_NAME})."


def render_top(chat_id: int) -> str:
    leaders = analytics_store.get_leaderboards("all", chat_id=chat_id, limit=10)
    started = analytics_store.get_tracking_started_at(chat_id=chat_id)
    return (
        "🏆 Топ текущего чата\n\n"
        "Сообщения:\n"
        f"{_rank(leaders['messages'])}\n\n"
        "Ответы Бер пользователям:\n"
        f"{_rank(leaders['replies'])}\n\n"
        "Реакции Бер на сообщения пользователей:\n"
        f"{_rank(leaders['bot_reactions'])}\n\n"
        f"{_tracking_label(started)}"
    )


def dashboard_keyboard(page: str, period: str) -> InlineKeyboardMarkup:
    if page == "system":
        top_row = [
            InlineKeyboardButton(
                "🔄 Обновить",
                callback_data=f"dashboard:system:{period}",
            )
        ]
    else:
        top_row = [
            InlineKeyboardButton(
                ("• " if value == period else "") + label,
                callback_data=f"dashboard:{page}:{value}",
            )
            for value, label in (
                ("24h", "24ч"),
                ("7d", "7д"),
                ("30d", "30д"),
                ("all", "Всё"),
            )
        ]
    page_buttons = [
        InlineKeyboardButton(
            ("• " if value == page else "") + label,
            callback_data=f"dashboard:{value}:{period}",
        )
        for value, label in PAGE_LABELS.items()
    ]
    return InlineKeyboardMarkup([top_row, page_buttons[:3], page_buttons[3:]])


def parse_dashboard_callback(data: str) -> tuple[str, str]:
    parts = (data or "").split(":")
    if len(parts) != 3 or parts[0] != "dashboard":
        return "overview", "7d"
    page = parts[1] if parts[1] in PAGE_LABELS else "overview"
    period = parts[2] if parts[2] in PERIOD_LABELS else "7d"
    return page, period


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return max(0.0, parsed)


def _as_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "н/д"
    total = max(0, round(seconds))
    if total < 60:
        return f"{total}с"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}м {secs}с" if secs else f"{minutes}м"
    if total < 86400:
        hours, rem = divmod(total, 3600)
        minutes = rem // 60
        return f"{hours}ч {minutes}м" if minutes else f"{hours}ч"
    days, rem = divmod(total, 86400)
    hours = rem // 3600
    return f"{days}д {hours}ч" if hours else f"{days}д"


def _format_bytes(size: int | None) -> str:
    if size is None:
        return "н/д"
    value = max(0, int(size))
    if value < 1024:
        return f"{value} Б"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} КБ"
    if value < 1024 ** 3:
        return f"{value / (1024 * 1024):.1f} МБ"
    return f"{value / (1024 ** 3):.2f} ГБ"


def _format_percent(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "н/д"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "н/д"
    if not math.isfinite(num):
        return "н/д"
    pct = round(num * 100) if 0.0 <= num <= 1.0 else round(num)
    return f"{max(0, min(100, pct))}%"


def _format_ratio(current: int | None, maximum: int | None) -> str:
    if current is None:
        return "н/д"
    if maximum is not None and maximum > 0:
        return f"{_integer(current)}/{_integer(maximum)}"
    return _integer(current)


def _format_next_summary(summary: dict[str, Any]) -> str:
    raw_at = summary.get("next_run_at")
    in_seconds = _as_nonneg_float(summary.get("next_run_in_seconds"))
    at_str: str | None = None
    if isinstance(raw_at, datetime):
        local_dt = (
            raw_at.astimezone(BOT_TZ)
            if raw_at.tzinfo is not None
            else raw_at.replace(tzinfo=BOT_TZ)
        )
        at_str = local_dt.strftime("%d.%m %H:%M")
    elif isinstance(raw_at, (int, float)) and not isinstance(raw_at, bool):
        at_str = datetime.fromtimestamp(float(raw_at), BOT_TZ).strftime("%d.%m %H:%M")
    elif isinstance(raw_at, str) and raw_at.strip():
        at_str = " ".join(raw_at.split())[:40]

    if at_str and in_seconds is not None:
        return f"{at_str} (через {_format_duration(in_seconds)})"
    if at_str:
        return at_str
    if in_seconds is not None:
        return f"через {_format_duration(in_seconds)}"
    return "н/д"


def _chat_label(row: dict[str, Any]) -> str:
    chat_id = row.get("chat_id")
    chat_type = str(row.get("chat_type") or "")
    if chat_type == "private":
        user_name = str(row.get("user_name") or "").strip()
        if user_name:
            return f"ЛС · {_name(user_name)} ({chat_id})"
        return f"ЛС {chat_id}"
    if chat_type in {"group", "supergroup"}:
        return f"Группа {chat_id}"
    if chat_id:
        return f"Чат {chat_id}"
    return "Неизвестный чат"


def _render_overview(period: str) -> str:
    overview = analytics_store.get_overview(period)
    if not overview:
        return "📊 Панель владельца\n\nСтатистика пока недоступна."
    prompt = overview["prompt_tokens"]
    cached = overview["cached_tokens"]
    cache_share = round(cached * 100 / prompt) if prompt else 0
    summary_calls = int(overview.get("summary_calls") or 0)
    if "summary_cost_microusd" in overview:
        summary_cost_microusd = int(overview.get("summary_cost_microusd") or 0)
    else:
        summary_cost_microusd = max(
            0, round(float(overview.get("summary_cost_usd") or 0.0) * 1_000_000)
        )
    summary_line = (
        f"\n  в т.ч. суммаризация: {_cost(summary_cost_microusd)} ({_integer(summary_calls)})"
        if summary_calls > 0 or summary_cost_microusd > 0
        else ""
    )
    return (
        f"📊 Панель владельца · {PERIOD_LABELS[period]}\n\n"
        f"Расходы чат-модели: {_cost(overview['cost_microusd'])}{summary_line}\n"
        f"Запросов к модели: {_integer(overview['requests'])}\n"
        f"Токены: {_integer(overview['total_tokens'])}\n"
        f"Кэш prompt: {_integer(cached)} ({cache_share}%)\n\n"
        f"Сообщений пользователей: {_integer(overview['messages'])}\n"
        f"Активных пользователей: {_integer(overview['active_users'])}\n"
        f"Ответов Бер: {_integer(overview['assistant_replies'])}\n"
        f"Реакций Бер: {_integer(overview['bot_reactions'])}\n"
        f"Реакций на Бер: {_integer(overview['incoming_reactions'])}"
    )


def _render_chats(period: str) -> str:
    chats = analytics_store.get_top_chats(
        since=analytics_store._cutoff(period),
        limit=8,
    )
    if not chats:
        return (
            f"💬 Расходы по чатам · {PERIOD_LABELS[period]}\n\n"
            "Данных по расходам пока нет."
        )
    lines = []
    for index, row in enumerate(chats, 1):
        if "cost_microusd" in row:
            cost_microusd = int(row["cost_microusd"])
        else:
            cost_microusd = max(
                0, round(float(row.get("cost_usd") or 0.0) * 1_000_000)
            )
        calls = int(row.get("calls") or 0)
        chat_calls = int(row.get("chat_calls") or 0)
        summary_calls = int(row.get("summary_calls") or 0)
        total_tokens = int(row.get("total_tokens") or 0)
        cache_pct = _format_percent(row.get("cache_hit_rate"))
        calls_text = (
            f"{_integer(calls)} вызов. (чат {_integer(chat_calls)} / сумм. {_integer(summary_calls)})"
            if summary_calls > 0
            else f"{_integer(calls)} вызов."
        )
        lines.append(
            f"{index}. {_chat_label(row)} — {_cost(cost_microusd)}\n"
            f"   {calls_text} · {_integer(total_tokens)} ток. · кэш {cache_pct}"
        )
    return f"💬 Расходы по чатам · {PERIOD_LABELS[period]}\n\n" + "\n".join(lines)


def _render_leaders(period: str) -> str:
    leaders = analytics_store.get_leaderboards(period, limit=5)
    return (
        f"🏆 Лидеры · {PERIOD_LABELS[period]}\n\n"
        "По сообщениям:\n"
        f"{_rank(leaders['messages'])}\n\n"
        "По расходам чат-модели:\n"
        f"{_rank(leaders['cost'], cost=True)}\n\n"
        "По ответам Бер:\n"
        f"{_rank(leaders['replies'])}\n\n"
        "По реакциям Бер:\n"
        f"{_rank(leaders['bot_reactions'])}"
    )


def _render_activity(period: str) -> str:
    activity = analytics_store.get_activity(period)
    hours = activity["hours"][:5]
    weekdays = activity["weekdays"]
    hour_lines = (
        "\n".join(f"  {hour:02d}:00–{hour:02d}:59 — {_integer(count)}" for hour, count in hours)
        or "  пока пусто"
    )
    weekday_lines = (
        "\n".join(f"  {_WEEKDAYS[day]} — {_integer(count)}" for day, count in weekdays)
        or "  пока пусто"
    )
    return (
        f"🕒 Активность · {PERIOD_LABELS[period]}\n\n"
        f"Самые активные часы ({TIMEZONE_NAME}):\n{hour_lines}\n\n"
        f"Дни недели:\n{weekday_lines}"
    )


def _render_errors(period: str) -> str:
    alerts = analytics_store.get_recent_alerts(period, limit=8)
    if not alerts:
        body = "Критических ошибок не зафиксировано."
    else:
        lines = []
        for alert in alerts:
            when = datetime.fromtimestamp(alert["occurred_at"], BOT_TZ)
            repeated = f" ×{alert['count']}" if alert["count"] > 1 else ""
            message = _error_message(alert.get("message") or "")
            lines.append(f"• {when:%d.%m %H:%M} [{alert['category']}]{repeated}\n  {message}")
        body = "\n".join(lines)
    return f"⚠️ Ошибки · {PERIOD_LABELS[period]}\n\n{body}"


def render_health_report(health: dict[str, Any]) -> str:
    """Format a compact plain-text owner diagnostics screen from a health dict.

    Expected optional sections in ``health``:
    - ``polling``: ``uptime_seconds``, ``seconds_since_poll``, ``polls_seen``,
      ``seconds_since_update``, ``heartbeat_age_seconds``, ``last_error_type``,
      ``last_error_age_seconds``
    - ``llm``: ``provider``, ``model``, ``cache_hit_rate_24h`` (0.0..1.0 ratio)
    - ``memory``: ``mem0_initialized``, ``qdrant_status`` (ok/timeout/error),
      ``qdrant_latency_ms``, ``sticker_count``, ``sticker_applied_version``,
      ``sticker_target_version``, ``mem0_facts_count``, ``sqlite_facts_count``,
      ``queue`` (``waiting``, ``pending``, ``processing``, ``dead``, ``needs_reconcile``)
    - ``caches``: ``histories``, ``media_image_cache``, ``media_image_cache_max``,
      ``media_description_cache``, ``media_description_cache_max``,
      ``message_buffer``, ``album_buffer``
    - ``storage``: ``db_size_bytes``, ``log_size_bytes``
    - ``summary``: ``next_run_at`` (datetime/timestamp/str), ``next_run_in_seconds``
    """
    data = _as_dict(health)
    polling = _as_dict(data.get("polling"))
    llm = _as_dict(data.get("llm"))
    memory = _as_dict(data.get("memory"))
    queue = _as_dict(memory.get("queue"))
    caches = _as_dict(data.get("caches"))
    storage = _as_dict(data.get("storage"))
    summary = _as_dict(data.get("summary"))

    # Polling liveness
    uptime = _as_nonneg_float(polling.get("uptime_seconds"))
    since_poll = _as_nonneg_float(polling.get("seconds_since_poll"))
    polls_seen = _as_int_or_none(polling.get("polls_seen"))
    since_update = _as_nonneg_float(polling.get("seconds_since_update"))
    heartbeat_age = _as_nonneg_float(polling.get("heartbeat_age_seconds"))
    last_error_type = polling.get("last_error_type")
    last_error_age = _as_nonneg_float(polling.get("last_error_age_seconds"))

    stale_ref = since_poll if since_poll is not None else uptime
    if uptime is None and since_poll is None:
        poll_badge = "⚪ не запущен"
    elif stale_ref is not None and stale_ref >= STALE_POLL_EXIT_SECONDS:
        poll_badge = "🔴 застрял"
    elif stale_ref is not None and stale_ref >= STALE_POLL_SECONDS:
        poll_badge = "🟡 задержка"
    else:
        poll_badge = "🟢 OK"

    polls_str = _integer(polls_seen) if polls_seen is not None else "н/д"
    poll_age_str = _format_duration(since_poll) if since_poll is not None else "нет"
    update_age_str = _format_duration(since_update) if since_update is not None else "нет"
    if isinstance(last_error_type, str) and last_error_type.strip():
        clean_err = " ".join(last_error_type.split())[:40]
        err_str = (
            f"ошибка: {clean_err} ({_format_duration(last_error_age)})"
            if last_error_age is not None
            else f"ошибка: {clean_err}"
        )
    else:
        err_str = "ошибок: нет"

    # Model & 24h prompt cache
    model_name = " ".join(str(llm.get("model") or "").split())[:60] or "н/д"
    provider_name = " ".join(str(llm.get("provider") or "").split())[:30]
    model_label = f"{model_name} ({provider_name})" if provider_name else model_name
    cache_24h = _format_percent(llm.get("cache_hit_rate_24h"))

    # Memory, Qdrant & stickers
    mem0_init = memory.get("mem0_initialized")
    if mem0_init is True:
        mem0_badge = "🟢 готов"
    elif mem0_init is False:
        mem0_badge = "🔴 не готов"
    else:
        mem0_badge = "⚪ н/д"

    qdrant_status = str(memory.get("qdrant_status") or "unknown").strip().lower()
    qdrant_ms = _as_nonneg_float(memory.get("qdrant_latency_ms"))
    latency_part = f" ({qdrant_ms:.0f} мс)" if qdrant_ms is not None else ""
    if qdrant_status == "ok":
        qdrant_badge = f"🟢 ok{latency_part}"
    elif qdrant_status == "timeout":
        qdrant_badge = f"🔴 timeout{latency_part}"
    elif qdrant_status == "error":
        qdrant_badge = f"🔴 error{latency_part}"
    elif qdrant_status == "disabled":
        qdrant_badge = "⚪ выкл."
    else:
        qdrant_badge = f"⚪ {qdrant_status}{latency_part}"

    mem0_facts = _as_int_or_none(memory.get("mem0_facts_count"))
    sqlite_facts = _as_int_or_none(memory.get("sqlite_facts_count"))
    mem0_facts_str = _integer(mem0_facts) if mem0_facts is not None else "н/д"
    sqlite_facts_str = _integer(sqlite_facts) if sqlite_facts is not None else "н/д"
    if mem0_facts is not None and sqlite_facts is not None:
        drift_suffix = (
            " (совпадают)" if mem0_facts == sqlite_facts else " (⚠️ рассинхрон)"
        )
    else:
        drift_suffix = ""

    sticker_count = _as_int_or_none(memory.get("sticker_count"))
    applied_ver = _as_int_or_none(memory.get("sticker_applied_version"))
    target_ver = _as_int_or_none(memory.get("sticker_target_version"))
    sticker_count_str = _integer(sticker_count) if sticker_count is not None else "н/д"
    if applied_ver is not None and target_ver is not None:
        ver_status = "🟢" if applied_ver == target_ver else "⚠️ устарел"
        sticker_ver_str = f"v{applied_ver}/v{target_ver} ({ver_status})"
    elif applied_ver is not None:
        sticker_ver_str = f"v{applied_ver}"
    else:
        sticker_ver_str = "н/д"

    q_wait = _as_int_or_none(queue.get("waiting"))
    q_pend = _as_int_or_none(queue.get("pending"))
    q_proc = _as_int_or_none(queue.get("processing"))
    q_dead = _as_int_or_none(queue.get("dead"))
    q_rec = _as_int_or_none(queue.get("needs_reconcile"))
    q_warn = " ⚠️" if (q_dead or 0) > 0 or (q_rec or 0) > 0 else ""
    queue_line = (
        f"wait {q_wait if q_wait is not None else '?'} / "
        f"pend {q_pend if q_pend is not None else '?'} / "
        f"proc {q_proc if q_proc is not None else '?'} / "
        f"dead {q_dead if q_dead is not None else '?'} / "
        f"rec {q_rec if q_rec is not None else '?'}{q_warn}"
    )

    # RAM caches & pending buffers
    histories_n = _as_int_or_none(caches.get("histories"))
    img_n = _as_int_or_none(caches.get("media_image_cache"))
    img_max = _as_int_or_none(caches.get("media_image_cache_max"))
    desc_n = _as_int_or_none(caches.get("media_description_cache"))
    desc_max = _as_int_or_none(caches.get("media_description_cache_max"))
    msg_buf = _as_int_or_none(caches.get("message_buffer"))
    alb_buf = _as_int_or_none(caches.get("album_buffer"))
    if msg_buf is None and alb_buf is None:
        pending_fallback = _as_int_or_none(caches.get("pending_buffers"))
        buffers_str = _integer(pending_fallback) if pending_fallback is not None else "н/д"
    else:
        total_buf = (msg_buf or 0) + (alb_buf or 0)
        if alb_buf:
            buffers_str = (
                f"{_integer(total_buf)} "
                f"(msg {_integer(msg_buf or 0)}, alb {_integer(alb_buf)})"
            )
        else:
            buffers_str = _integer(total_buf)

    # Disk sizes & next scheduled summary
    db_size_str = _format_bytes(_as_int_or_none(storage.get("db_size_bytes")))
    log_size_str = _format_bytes(_as_int_or_none(storage.get("log_size_bytes")))
    next_summary_str = _format_next_summary(summary)

    return (
        "🩺 Состояние системы\n\n"
        f"📡 Polling: {poll_badge}\n"
        f"  аптайм: {_format_duration(uptime)} · опросов: {polls_str}\n"
        f"  последний poll: {poll_age_str} · апдейт: {update_age_str}\n"
        f"  heartbeat: {_format_duration(heartbeat_age)} · {err_str}\n\n"
        f"🤖 Модель: {model_label}\n"
        f"  кэш prompt (24ч): {cache_24h}\n\n"
        "🧠 Память и Qdrant:\n"
        f"  Mem0: {mem0_badge} · Qdrant: {qdrant_badge}\n"
        f"  факты: Mem0 {mem0_facts_str} / SQLite {sqlite_facts_str}{drift_suffix}\n"
        f"  стикеры: {sticker_count_str} · индекс {sticker_ver_str}\n"
        f"  очередь: {queue_line}\n\n"
        "📦 Кэши и буферы:\n"
        f"  истории: {_integer(histories_n) if histories_n is not None else 'н/д'} · "
        f"фото: {_format_ratio(img_n, img_max)} · "
        f"описания: {_format_ratio(desc_n, desc_max)} · "
        f"буферы: {buffers_str}\n\n"
        "💾 Диск и расписание:\n"
        f"  БД: {db_size_str} · лог: {log_size_str}\n"
        f"  след. суммаризация: {next_summary_str}"
    )


def _render_system(health: dict[str, Any] | None) -> str:
    if health is None:
        return "🩺 Состояние системы\n\nДанные диагностики пока недоступны."
    return render_health_report(health)


def render_dashboard(
    page: str = "overview",
    period: str = "7d",
    health: dict[str, Any] | None = None,
) -> tuple[str, InlineKeyboardMarkup]:
    page = page if page in PAGE_LABELS else "overview"
    period = period if period in PERIOD_LABELS else "7d"
    if page == "system":
        return _render_system(health), dashboard_keyboard(page, period)
    renderers = {
        "overview": _render_overview,
        "chats": _render_chats,
        "leaders": _render_leaders,
        "activity": _render_activity,
        "errors": _render_errors,
    }
    text = renderers[page](period)
    if page == "overview":
        started = analytics_store.get_tracking_started_at()
        text += f"\n\n{_tracking_label(started)}"
    return text, dashboard_keyboard(page, period)

