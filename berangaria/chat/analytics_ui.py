"""Telegram-native HTML rendering for public chat stats and the owner dashboard."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from berangaria.analytics import store as analytics_store
from berangaria.chat.ui_kit import (
    bar,
    blockquote,
    btn,
    btn_primary,
    card,
    code,
    esc,
    pre,
)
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
_PERIOD_BUTTONS: tuple[tuple[str, str], ...] = (
    ("24h", "24ч"),
    ("7d", "7д"),
    ("30d", "30д"),
    ("all", "Всё"),
)
PAGE_LABELS = {
    "overview": "Обзор",
    "chats": "Чаты",
    "leaders": "Лидеры",
    "activity": "Активность",
    "errors": "Ошибки",
    "system": "Система",
}
_PAGE_TAB_BUTTONS: tuple[tuple[str, str], ...] = (
    ("overview", "📊 Обзор"),
    ("chats", "💬 Чаты"),
    ("leaders", "🏆 Лидеры"),
    ("activity", "📈 Активность"),
    ("errors", "⚠️ Ошибки"),
    ("system", "🩺 Система"),
)
TOP_TAB_LABELS = {
    "messages": "💬 Сообщения",
    "replies": "🤖 Ответы",
    "reactions": "💟 Реакции",
}
_TOP_TAB_TITLES = {
    "messages": "💬 Сообщения",
    "replies": "🤖 Ответы Бер пользователям",
    "reactions": "💟 Реакции Бер на сообщения",
}
_TOP_TAB_STORE_KEYS = {
    "messages": "messages",
    "replies": "replies",
    "reactions": "bot_reactions",
}
_MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}
_WEEKDAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")


def _name(value: str) -> str:
    return " ".join((value or "Без имени").split())[:40]


def _error_message(value: str, *, max_chars: int = 240) -> str:
    cleaned = " ".join((value or "").split())
    return cleaned[:max_chars] if cleaned else "(без описания)"


def _integer(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


def _cost(microusd: int) -> str:
    usd = int(microusd) / 1_000_000
    return f"${usd:.6f}" if usd < 0.01 else f"${usd:.4f}"


def _rank_lines(
    rows: list[dict[str, Any]],
    *,
    cost: bool = False,
    empty: str = "пока пусто",
) -> list[str]:
    if not rows:
        return [f"<i>{esc(empty)}</i>"]
    lines: list[str] = []
    for index, row in enumerate(rows, 1):
        medal = _MEDALS.get(index, f"<b>{index}.</b>")
        raw_val = _cost(row["value"]) if cost else _integer(row["value"])
        formatted_val = code(raw_val) if cost else f"<b>{esc(raw_val)}</b>"
        lines.append(f"{medal} {esc(_name(row['name']))} — {formatted_val}")
    return lines


def _tracking_label(timestamp: float | None) -> str:
    if timestamp is None:
        return "Статистика начнёт собираться после обновления бота."
    local = datetime.fromtimestamp(timestamp, BOT_TZ)
    return f"Собирается с {local:%d.%m.%Y %H:%M} ({TIMEZONE_NAME})."


def parse_top_callback(data: str) -> tuple[str, str]:
    """Parse ``top:{period}:{tab}`` callback data into ``(period, tab)``."""
    parts = (data or "").split(":")
    if len(parts) != 3 or parts[0] != "top":
        return "all", "messages"
    period = parts[1] if parts[1] in PERIOD_LABELS else "all"
    tab = parts[2] if parts[2] in _TOP_TAB_STORE_KEYS else "messages"
    return period, tab


def top_keyboard(
    period: str = "all",
    tab: str = "messages",
) -> InlineKeyboardMarkup:
    """Build interactive period + metric tabs for ``/top``."""
    norm_period = period if period in PERIOD_LABELS else "all"
    norm_tab = tab if tab in _TOP_TAB_STORE_KEYS else "messages"
    period_row = [
        btn_primary(label, f"top:{value}:{norm_tab}")
        if value == norm_period
        else btn(label, f"top:{value}:{norm_tab}")
        for value, label in _PERIOD_BUTTONS
    ]
    tab_row = [
        btn_primary(label, f"top:{norm_period}:{value}")
        if value == norm_tab
        else btn(label, f"top:{norm_period}:{value}")
        for value, label in TOP_TAB_LABELS.items()
    ]
    return InlineKeyboardMarkup([period_row, tab_row])


def render_top(
    chat_id: int | str | None = None,
    period: str = "all",
    tab: str = "messages",
) -> str:
    """Render HTML leaderboard for ``/top``.

    Accepts ``render_top(chat_id)``, ``render_top(chat_id, period, tab)``,
    ``render_top()`` (global), and ``render_top(period="7d", tab="replies")``.
    """
    resolved_chat_id: int | None
    resolved_period = period
    resolved_tab = tab
    if isinstance(chat_id, str):
        # Support positional (period, tab) calls when chat_id is omitted.
        if period in _TOP_TAB_STORE_KEYS and tab == "messages":
            resolved_tab = period
        resolved_period = chat_id
        resolved_chat_id = None
    elif isinstance(chat_id, int) and not isinstance(chat_id, bool):
        resolved_chat_id = chat_id
    else:
        resolved_chat_id = None

    norm_period = resolved_period if resolved_period in PERIOD_LABELS else "all"
    norm_tab = resolved_tab if resolved_tab in _TOP_TAB_STORE_KEYS else "messages"

    leaders = analytics_store.get_leaderboards(
        norm_period, chat_id=resolved_chat_id, limit=10
    )
    started = analytics_store.get_tracking_started_at(chat_id=resolved_chat_id)
    store_key = _TOP_TAB_STORE_KEYS[norm_tab]
    rows = leaders.get(store_key, []) if isinstance(leaders, dict) else []

    scope_title = (
        "Топ текущего чата" if resolved_chat_id is not None else "Топ активности"
    )
    header = f"🏆 <b>{scope_title} · {esc(PERIOD_LABELS[norm_period])}</b>"
    body = card(_TOP_TAB_TITLES[norm_tab], _rank_lines(rows))
    footer = f"<i>{esc(_tracking_label(started))}</i>"
    return f"{header}\n\n{body}\n\n{footer}"


def dashboard_keyboard(page: str, period: str) -> InlineKeyboardMarkup:
    """Build Bot API 10.0 styled navigation keyboard for ``/dashboard``."""
    norm_page = page if page in PAGE_LABELS else "overview"
    norm_period = period if period in PERIOD_LABELS else "7d"

    if norm_page == "system":
        top_row = [
            btn_primary("🔄 Обновить", f"dashboard:system:{norm_period}"),
            btn("🔐 Доступ", "access:view:users:0"),
        ]
    else:
        top_row = [
            btn_primary(label, f"dashboard:{norm_page}:{value}")
            if value == norm_period
            else btn(label, f"dashboard:{norm_page}:{value}")
            for value, label in _PERIOD_BUTTONS
        ]

    page_buttons = [
        btn_primary(label, f"dashboard:{value}:{norm_period}")
        if value == norm_page
        else btn(label, f"dashboard:{value}:{norm_period}")
        for value, label in _PAGE_TAB_BUTTONS
    ]
    rows: list[list[InlineKeyboardButton]] = [
        top_row,
        page_buttons[:3],
        page_buttons[3:],
    ]
    if norm_page != "system":
        utility_row = [btn("🔄 Обновить", f"dashboard:{norm_page}:{norm_period}")]
        if norm_page == "overview":
            utility_row.append(btn("🔐 Доступ", "access:view:users:0"))
        rows.append(utility_row)
    return InlineKeyboardMarkup(rows)


def health_keyboard() -> InlineKeyboardMarkup:
    """Build quick refresh + dashboard navigation keyboard for ``/health``."""
    return InlineKeyboardMarkup(
        [
            [
                btn_primary("🔄 Обновить", "health:refresh"),
                btn("📊 Панель", "dashboard:overview:7d"),
            ]
        ]
    )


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


def _as_ratio(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    ratio = num if 0.0 <= num <= 1.0 else num / 100.0
    return min(1.0, max(0.0, ratio))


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
    if value < 1024**3:
        return f"{value / (1024 * 1024):.1f} МБ"
    return f"{value / (1024 ** 3):.2f} ГБ"


def _format_percent(value: Any) -> str:
    ratio = _as_ratio(value)
    if ratio is None:
        return "н/д"
    return f"{round(ratio * 100)}%"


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


def _chat_label_html(row: dict[str, Any]) -> str:
    chat_id = row.get("chat_id")
    chat_type = str(row.get("chat_type") or "")
    if chat_type == "private":
        user_name = str(row.get("user_name") or "").strip()
        if user_name:
            return f"ЛС · {esc(_name(user_name))} ({code(chat_id)})"
        return f"ЛС {code(chat_id)}"
    if chat_type in {"group", "supergroup"}:
        return f"Группа {code(chat_id)}"
    if chat_id:
        return f"Чат {code(chat_id)}"
    return "Неизвестный чат"


def _render_overview(period: str) -> str:
    overview = analytics_store.get_overview(period)
    if not overview:
        return (
            "📊 <b>Панель владельца</b>\n\n"
            f"{blockquote(['Статистика пока недоступна.'])}"
        )
    prompt = int(overview["prompt_tokens"])
    cached = int(overview["cached_tokens"])
    cache_ratio = min(1.0, max(0.0, cached / prompt)) if prompt else 0.0
    cache_share = round(cache_ratio * 100)
    summary_calls = int(overview.get("summary_calls") or 0)
    if "summary_cost_microusd" in overview:
        summary_cost_microusd = int(overview.get("summary_cost_microusd") or 0)
    else:
        summary_cost_microusd = max(
            0, round(float(overview.get("summary_cost_usd") or 0.0) * 1_000_000)
        )

    llm_lines = [f"Расходы чат-модели: {code(_cost(overview['cost_microusd']))}"]
    if summary_calls > 0 or summary_cost_microusd > 0:
        llm_lines.append(
            f"  в т.ч. суммаризация: {code(_cost(summary_cost_microusd))} "
            f"({_integer(summary_calls)})"
        )
    llm_lines.extend(
        [
            f"Запросов к модели: <b>{_integer(overview['requests'])}</b>",
            f"Токены: {code(_integer(overview['total_tokens']))}",
            (
                f"Кэш prompt: {code(bar(cache_ratio, width=10))} "
                f"<b>{cache_share}%</b> ({_integer(cached)})"
            ),
        ]
    )

    chat_lines = [
        f"Сообщений пользователей: <b>{_integer(overview['messages'])}</b>",
        f"Активных пользователей: <b>{_integer(overview['active_users'])}</b>",
        f"Ответов Бер: <b>{_integer(overview['assistant_replies'])}</b>",
        (
            f"Реакций Бер: <b>{_integer(overview['bot_reactions'])}</b> · "
            f"на Бер: <b>{_integer(overview['incoming_reactions'])}</b>"
        ),
    ]
    return (
        f"📊 <b>Панель владельца · {esc(PERIOD_LABELS[period])}</b>\n\n"
        f"{card('💰 LLM и токены', llm_lines)}\n\n"
        f"{card('💬 Активность чатов', chat_lines)}"
    )


def _render_chats(period: str) -> str:
    chats = analytics_store.get_top_chats(
        since=analytics_store._cutoff(period),
        limit=8,
    )
    header = f"💬 <b>Расходы по чатам · {esc(PERIOD_LABELS[period])}</b>"
    if not chats:
        return f"{header}\n\n{blockquote(['Данных по расходам пока нет.'])}"

    costs: list[int] = []
    for row in chats:
        if "cost_microusd" in row:
            costs.append(max(0, int(row["cost_microusd"])))
        else:
            costs.append(max(0, round(float(row.get("cost_usd") or 0.0) * 1_000_000)))
    total_cost = sum(costs)

    blocks: list[str] = []
    for index, (row, cost_microusd) in enumerate(zip(chats, costs, strict=True), 1):
        calls = int(row.get("calls") or 0)
        chat_calls = int(row.get("chat_calls") or 0)
        summary_calls = int(row.get("summary_calls") or 0)
        total_tokens = int(row.get("total_tokens") or 0)
        cache_pct = _format_percent(row.get("cache_hit_rate"))
        share = (cost_microusd / total_cost) if total_cost > 0 else 0.0
        share_pct = round(share * 100)
        calls_text = (
            f"{_integer(calls)} вызов. (чат {_integer(chat_calls)} / сумм. {_integer(summary_calls)})"
            if summary_calls > 0
            else f"{_integer(calls)} вызов."
        )
        blocks.append(
            blockquote(
                [
                    f"<b>{index}.</b> {_chat_label_html(row)} — <b>{esc(_cost(cost_microusd))}</b>",
                    f"{code(bar(share, width=8))} {share_pct}% · {calls_text}",
                    f"{_integer(total_tokens)} ток. · кэш {cache_pct}",
                ]
            )
        )
    return f"{header}\n\n" + "\n".join(blocks)


def _render_leaders(period: str) -> str:
    leaders = analytics_store.get_leaderboards(period, limit=5)
    return (
        f"🏆 <b>Лидеры · {esc(PERIOD_LABELS[period])}</b>\n\n"
        f"{card('💬 По сообщениям', _rank_lines(leaders['messages']))}\n\n"
        f"{card('💰 По расходам чат-модели', _rank_lines(leaders['cost'], cost=True))}\n\n"
        f"{card('🤖 По ответам Бер', _rank_lines(leaders['replies']))}\n\n"
        f"{card('💟 По реакциям Бер', _rank_lines(leaders['bot_reactions']))}"
    )


def _render_activity(period: str) -> str:
    activity = analytics_store.get_activity(period)
    hours = activity["hours"][:5]
    weekdays = [
        (day, count)
        for day, count in activity["weekdays"]
        if 0 <= int(day) < len(_WEEKDAYS)
    ]

    if hours:
        max_hour = max(count for _, count in hours) or 1
        hour_chart = pre(
            "\n".join(
                f"{int(hour):02d}:00 {bar(count / max_hour, width=10, filled='█', empty='░')} {_integer(count)}"
                for hour, count in hours
            )
        )
    else:
        hour_chart = blockquote(["<i>пока пусто</i>"])

    if weekdays:
        ordered_days = sorted(weekdays, key=lambda item: int(item[0]))
        max_day = max(count for _, count in ordered_days) or 1
        weekday_chart = pre(
            "\n".join(
                f"{_WEEKDAYS[int(day)]} {bar(count / max_day, width=10, filled='█', empty='░')} {_integer(count)}"
                for day, count in ordered_days
            )
        )
    else:
        weekday_chart = blockquote(["<i>пока пусто</i>"])

    return (
        f"📈 <b>Активность · {esc(PERIOD_LABELS[period])}</b>\n\n"
        f"<b>Самые активные часы ({esc(TIMEZONE_NAME)})</b>\n{hour_chart}\n\n"
        f"<b>Дни недели</b>\n{weekday_chart}"
    )


def _render_errors(period: str) -> str:
    alerts = analytics_store.get_recent_alerts(period, limit=8)
    header = f"⚠️ <b>Ошибки · {esc(PERIOD_LABELS[period])}</b>"
    if not alerts:
        return f"{header}\n\n{blockquote(['Критических ошибок не зафиксировано.'])}"
    blocks: list[str] = []
    for alert in alerts:
        when = datetime.fromtimestamp(alert["occurred_at"], BOT_TZ)
        count = int(alert.get("count") or 1)
        repeated = f" ×{count}" if count > 1 else ""
        category = esc(alert.get("category") or "Alert")
        message = esc(_error_message(alert.get("message") or "", max_chars=240))
        blocks.append(
            blockquote(
                [
                    f"<b>[{category}]</b>{repeated} · <i>{when:%d.%m %H:%M}</i>",
                    message,
                ],
                expandable=True,
            )
        )
    return f"{header}\n\n" + "\n".join(blocks)


def _cache_usage_line(label: str, current: int | None, maximum: int | None) -> str:
    ratio_text = _format_ratio(current, maximum)
    if current is not None and maximum is not None and maximum > 0:
        ratio = min(1.0, max(0.0, current / maximum))
        pct = round(ratio * 100)
        return f"{label}: {code(ratio_text)} {code(bar(ratio, width=8))} {pct}%"
    return f"{label}: {code(ratio_text)}"


def render_health_report(health: dict[str, Any]) -> str:
    """Format an HTML owner diagnostics screen from a live health snapshot."""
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
    update_age_str = (
        _format_duration(since_update) if since_update is not None else "нет"
    )
    if isinstance(last_error_type, str) and last_error_type.strip():
        clean_err = esc(" ".join(last_error_type.split())[:40])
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
    cache_ratio = _as_ratio(llm.get("cache_hit_rate_24h"))
    cache_24h = _format_percent(llm.get("cache_hit_rate_24h"))
    cache_line = (
        f"кэш prompt (24ч): {cache_24h} {code(bar(cache_ratio, width=8))}"
        if cache_ratio is not None
        else f"кэш prompt (24ч): {cache_24h}"
    )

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
        qdrant_badge = f"⚪ {esc(qdrant_status)}{latency_part}"

    mem0_facts = _as_int_or_none(memory.get("mem0_facts_count"))
    sqlite_facts = _as_int_or_none(memory.get("sqlite_facts_count"))
    facts_drift = _as_int_or_none(memory.get("facts_drift"))
    if facts_drift is None and mem0_facts is not None and sqlite_facts is not None:
        facts_drift = mem0_facts - sqlite_facts
    mem0_facts_str = _integer(mem0_facts) if mem0_facts is not None else "н/д"
    sqlite_facts_str = _integer(sqlite_facts) if sqlite_facts is not None else "н/д"
    if facts_drift == 0:
        drift_suffix = " (совпадают)"
    elif facts_drift is not None:
        drift_suffix = f" (⚠️ рассинхрон {facts_drift:+d})"
    else:
        drift_suffix = ""

    sticker_count = _as_int_or_none(memory.get("sticker_count"))
    learned_stickers = _as_int_or_none(memory.get("learned_stickers_count"))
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
    learned_suffix = (
        f" · добавлено: {_integer(learned_stickers)}"
        if learned_stickers is not None
        else ""
    )

    q_wait = _as_int_or_none(queue.get("waiting"))
    q_pend = _as_int_or_none(queue.get("pending"))
    q_proc = _as_int_or_none(queue.get("processing"))
    q_dead = _as_int_or_none(queue.get("dead"))
    q_rec = _as_int_or_none(queue.get("needs_reconcile"))
    q_warn = " ⚠️" if (q_dead or 0) > 0 or (q_rec or 0) > 0 else ""
    queue_core = (
        f"wait {q_wait if q_wait is not None else '?'} / "
        f"pend {q_pend if q_pend is not None else '?'} / "
        f"proc {q_proc if q_proc is not None else '?'} / "
        f"dead {q_dead if q_dead is not None else '?'} / "
        f"rec {q_rec if q_rec is not None else '?'}"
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
        buffers_str = (
            _integer(pending_fallback) if pending_fallback is not None else "н/д"
        )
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

    polling_card = card(
        f"📡 Polling: {poll_badge}",
        [
            f"аптайм: {_format_duration(uptime)} · опросов: {polls_str}",
            f"последний poll: {poll_age_str} · апдейт: {update_age_str}",
            f"heartbeat: {_format_duration(heartbeat_age)} · {err_str}",
        ],
    )
    llm_card = card(
        "🤖 LLM",
        [
            f"Модель: {code(model_label)}",
            cache_line,
        ],
    )
    memory_card = card(
        "🧠 Память и Qdrant",
        [
            f"Mem0: {mem0_badge} · Qdrant: {qdrant_badge}",
            f"факты: Mem0 {mem0_facts_str} / SQLite {sqlite_facts_str}{drift_suffix}",
            f"стикеры: {sticker_count_str} · индекс {sticker_ver_str}{learned_suffix}",
            f"очередь: {code(queue_core)}{q_warn}",
        ],
    )
    caches_card = card(
        "📦 Кэши и буферы",
        [
            f"истории: {_integer(histories_n) if histories_n is not None else 'н/д'} · буферы: {buffers_str}",
            _cache_usage_line("фото", img_n, img_max),
            _cache_usage_line("описания", desc_n, desc_max),
        ],
    )
    storage_card = card(
        "💾 Хранилище и расписание",
        [
            f"БД: {db_size_str} · лог: {log_size_str}",
            f"след. суммаризация: {esc(next_summary_str)}",
        ],
    )
    return (
        "🩺 <b>Состояние системы</b>\n\n"
        f"{polling_card}\n\n"
        f"{llm_card}\n\n"
        f"{memory_card}\n\n"
        f"{caches_card}\n\n"
        f"{storage_card}"
    )


def _render_system(health: dict[str, Any] | None) -> str:
    if health is None:
        return (
            "🩺 <b>Состояние системы</b>\n\n"
            f"{blockquote(['Данные диагностики пока недоступны.'])}"
        )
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
        text += f"\n\n<i>{esc(_tracking_label(started))}</i>"
    return text, dashboard_keyboard(page, period)
