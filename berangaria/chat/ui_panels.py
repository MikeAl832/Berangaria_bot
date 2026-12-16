"""Pure HTML + Bot API 10.0 styled-keyboard renderers for chat & access panels."""

from __future__ import annotations

import math
from collections.abc import Iterable

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from berangaria.chat.ui_kit import (
    bar,
    blockquote,
    btn,
    btn_copy,
    btn_danger,
    btn_primary,
    btn_success,
    card,
    code,
    esc,
    user_link,
)

AUTO_SUMMARY_THRESHOLD_RATIO = 0.85
CONTEXT_WARNING_PERCENT = 80
RANDOM_PRESET_ROWS: tuple[tuple[tuple[int, str], ...], ...] = (
    ((0, "0% Выкл"), (5, "5%"), (15, "15%")),
    ((30, "30%"), (50, "50%"), (100, "100%")),
)


def _integer(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


def render_start_card(
    *,
    is_group: bool,
    is_owner_private: bool,
    bot_name: str = "Бер",
) -> str:
    """Render the HTML ``/start`` card matching scoped ``app.py`` command lists."""
    safe_name = esc(" ".join(str(bot_name or "Бер").split()) or "Бер")
    owner_dm = bool(is_owner_private and not is_group)
    header = f"👋 <b>Привет! Я {safe_name}</b>"

    if is_group:
        how_to = card(
            "📌 Как позвать в группе",
            [
                "Ответить на моё сообщение (reply)",
                "Упомянуть меня через @username",
                f"Обратиться по имени — <b>{safe_name}</b>",
            ],
        )
        commands = card(
            "🛠 Команды группы",
            [
                f"{code('/stats')} — статистика контекста",
                f"{code('/top')} — лидерборд активности чата",
                f"{code('/random')} — шанс случайных ответов (0–100)",
                f"{code('/summarize')} — сжать историю диалога",
                f"{code('/clear')} — очистить историю чата",
                f"{code('/ping')} — проверка живости",
            ],
        )
        return f"{header}\n\n{how_to}\n\n{commands}"

    commands = card(
        "🛠 Команды",
        [
            f"{code('/stats')} — статистика контекста",
            f"{code('/summarize')} — сжать историю диалога",
            f"{code('/clear')} — очистить историю диалога",
            f"{code('/ping')} — проверка живости",
        ],
    )
    if not owner_dm:
        return f"{header}\n\n{commands}"

    owner_commands = card(
        "👑 Команды владельца",
        [
            f"{code('/dashboard')} — панель владельца и аналитика",
            f"{code('/health')} — диагностика системы",
            f"{code('/access')} — списки доступа",
            f"{code('/allow')} · {code('/deny')} — выдать или отозвать доступ",
            f"{code('/steal')} · {code('/addpack')} — добавить стикер или пак",
        ],
    )
    return f"{header}\n\n{commands}\n\n{owner_commands}"


def start_keyboard(
    *,
    is_group: bool,
    is_owner_private: bool,
) -> InlineKeyboardMarkup:
    """Build quick-action inline buttons for ``/start`` by chat scope."""
    owner_dm = bool(is_owner_private and not is_group)
    if is_group:
        return InlineKeyboardMarkup(
            [
                [
                    btn("📊 Статистика", "stats:refresh"),
                    btn("🏆 Топ", "top:7d:messages"),
                ]
            ]
        )
    if owner_dm:
        return InlineKeyboardMarkup(
            [
                [
                    btn_primary("📊 Панель", "dashboard:overview:7d"),
                    btn("🩺 Система", "dashboard:system:7d"),
                ],
                [
                    btn("🔐 Доступ", "access:view:users:0"),
                    btn("📊 Статистика", "stats:refresh"),
                ],
            ]
        )
    return InlineKeyboardMarkup([[btn("📊 Статистика", "stats:refresh")]])


def render_stats_card(
    *,
    message_count: int,
    total_tokens: int,
    max_tokens: int,
    api_calls: int,
    is_group: bool,
    random_reply_chance: int,
    summary_eligible: bool,
) -> str:
    """Render context/usage statistics with a fill bar toward 85% auto-summary."""
    messages = max(0, int(message_count))
    tokens = max(0, int(total_tokens))
    max_tok = max(0, int(max_tokens))
    calls = max(0, int(api_calls))

    threshold_tokens = (
        max(1, round(max_tok * AUTO_SUMMARY_THRESHOLD_RATIO))
        if max_tok > 0
        else 0
    )
    fill_ratio = (
        min(1.0, max(0.0, tokens / threshold_tokens))
        if threshold_tokens > 0
        else 0.0
    )
    fill_pct = min(100, max(0, round(fill_ratio * 100)))
    warn_badge = " ⚠️" if fill_pct >= CONTEXT_WARNING_PERCENT else ""

    scope_label = "группы" if is_group else "личного чата"
    header = f"📊 <b>Статистика {scope_label}</b>"

    context_lines = [
        f"Сообщений в истории: <b>{_integer(messages)}</b>",
        f"Токены: {code(f'{_integer(tokens)} / {_integer(max_tok)}')}"
        + (
            f" (автосжатие: {code(_integer(threshold_tokens))})"
            if threshold_tokens > 0
            else ""
        ),
        f"До автосжатия (85%): {code(f'[{bar(fill_ratio, width=10)}] {fill_pct}%')}{warn_badge}",
        f"Вызовов API: <b>{_integer(calls)}</b>",
    ]
    if is_group:
        chance = max(0, min(100, int(random_reply_chance)))
        context_lines.append(f"🎲 Базовый шанс случайного ответа: <b>{chance}%</b>")

    body = card("💬 Контекст диалога", context_lines)
    if summary_eligible:
        return f"{header}\n\n{body}\n\n<i>Историю можно сжать кнопкой ниже или через /summarize.</i>"
    return f"{header}\n\n{body}"


def stats_keyboard(
    *,
    summary_eligible: bool,
    can_admin: bool,
) -> InlineKeyboardMarkup:
    """Build inline action buttons for ``/stats``."""
    rows: list[list[InlineKeyboardButton]] = []
    action_row: list[InlineKeyboardButton] = []
    if summary_eligible:
        action_row.append(btn("📝 Сжать", "stats:summarize"))
    if can_admin:
        action_row.append(btn("🧹 Очистить", "stats:clear"))
    if action_row:
        rows.append(action_row)
    rows.append([btn("🔄 Обновить", "stats:refresh")])
    return InlineKeyboardMarkup(rows)


def render_random_card(chance: int) -> str:
    """Render the interactive ``/random`` control card."""
    pct = max(0, min(100, int(chance)))
    status_line = (
        f"Базовый шанс: <b>выключено</b> ({code('0%')})"
        if pct == 0
        else f"Базовый шанс: <b>{pct}%</b> {code(bar(pct / 100.0, width=10))}"
    )
    body = card(
        "🎲 Шанс случайных ответов",
        [
            status_line,
            "Фактическая вероятность зависит от активности чата.",
            f"Выберите пресет ниже или введите {code('/random 0-100')}.",
        ],
    )
    return body


def random_keyboard(current_chance: int) -> InlineKeyboardMarkup:
    """Build the 2-row preset selector for ``/random``."""
    active = max(0, min(100, int(current_chance)))
    rows: list[list[InlineKeyboardButton]] = []
    for preset_row in RANDOM_PRESET_ROWS:
        buttons: list[InlineKeyboardButton] = []
        for pct, label in preset_row:
            cb = f"random:set:{pct}"
            if pct == 0:
                buttons.append(btn_danger(label, cb) if active == 0 else btn(label, cb))
            elif active == pct:
                buttons.append(btn_primary(label, cb))
            else:
                buttons.append(btn(label, cb))
        rows.append(buttons)
    return InlineKeyboardMarkup(rows)


def render_clear_confirm(*, message_count: int, total_tokens: int) -> str:
    """Render the confirmation prompt before clearing chat history."""
    messages = max(0, int(message_count))
    tokens = max(0, int(total_tokens))
    return card(
        "🧹 Очистить историю диалога?",
        [
            f"Сейчас в контексте: <b>{_integer(messages)}</b> сообщ. · {code(_integer(tokens))} ток.",
            "Текущая переписка в этом чате будет удалена без восстановления.",
            "<i>Долговременная память не затрагивается.</i>",
        ],
    )


def clear_confirm_keyboard(user_id: int) -> InlineKeyboardMarkup:
    """Build destructive confirmation buttons scoped to ``user_id``."""
    uid = int(user_id)
    return InlineKeyboardMarkup(
        [
            [
                btn_danger("🗑 Очистить", f"clear:confirm:{uid}"),
                btn("Отмена", f"clear:cancel:{uid}"),
            ]
        ]
    )


def _clean_id_set(values: Iterable[int]) -> set[int]:
    return {
        int(item)
        for item in values
        if isinstance(item, int) and not isinstance(item, bool)
    }


def render_access_panel(
    *,
    tab: str,
    page: int,
    base_ids: Iterable[int],
    extra_ids: Iterable[int],
    revoked_ids: Iterable[int],
    owner_id: int | None = None,
    page_size: int = 5,
    other_count: int | None = None,
) -> tuple[str, InlineKeyboardMarkup]:
    """Render the paginated HTML owner access panel and styled inline keyboard."""
    norm_tab = "groups" if tab == "groups" else "users"
    kind = "group" if norm_tab == "groups" else "user"
    size = max(1, int(page_size))

    base_set = _clean_id_set(base_ids)
    extra_set = _clean_id_set(extra_ids)
    revoked_set = _clean_id_set(revoked_ids)

    owner_int = (
        int(owner_id)
        if norm_tab == "users"
        and owner_id is not None
        and not isinstance(owner_id, bool)
        else None
    )
    if owner_int is not None:
        revoked_set.discard(owner_int)

    effective_active = (base_set | extra_set) - revoked_set
    if owner_int is not None:
        effective_active.add(owner_int)

    ordered_active: list[int] = []
    if owner_int is not None and owner_int in effective_active:
        ordered_active.append(owner_int)
    ordered_active.extend(sorted(uid for uid in effective_active if uid != owner_int))
    ordered_revoked = sorted(revoked_set)

    # Combine active + revoked into a single paginated stream of (item_id, status).
    entries: list[tuple[int, str]] = []
    for item_id in ordered_active:
        if owner_int is not None and item_id == owner_int:
            entries.append((item_id, "owner"))
        elif item_id in extra_set and item_id not in base_set:
            entries.append((item_id, "extra"))
        else:
            entries.append((item_id, "base"))
    for item_id in ordered_revoked:
        entries.append((item_id, "revoked"))

    total_pages = max(1, math.ceil(len(entries) / size))
    clamped_page = max(0, min(int(page), total_pages - 1))
    start = clamped_page * size
    page_entries = entries[start : start + size]

    active_lines: list[str] = []
    revoked_lines: list[str] = []
    for item_id, status in page_entries:
        if norm_tab == "users":
            identity = f"{user_link(item_id, str(item_id))} · {code(item_id)}"
        else:
            identity = code(item_id)

        if status == "owner":
            active_lines.append(f"{identity} · 👑 владелец")
        elif status == "extra":
            active_lines.append(f"{identity} · ➕ добавлен")
        elif status == "base":
            active_lines.append(identity)
        else:
            revoked_lines.append(f"{identity} · 🚫 отозван")

    tab_heading = "Пользователи" if norm_tab == "users" else "Группы"
    page_suffix = (
        f" · стр. {clamped_page + 1}/{total_pages}" if total_pages > 1 else ""
    )
    sections: list[str] = [f"🔐 <b>Списки доступа · {tab_heading}{page_suffix}</b>"]
    if not entries:
        sections.append(blockquote(["Список пока пуст."]))
    else:
        if active_lines:
            sections.append(card(f"✅ Активные ({len(effective_active)})", active_lines))
        if revoked_lines:
            sections.append(card(f"🚫 Отозванные ({len(ordered_revoked)})", revoked_lines))

    sections.append(
        "<i>Ручное управление: /allow [user|group] &lt;id&gt; или /deny [user|group] &lt;id&gt;.</i>"
    )
    text = "\n\n".join(sections)

    # Build keyboard: tabs, per-item actions, optional pagination, utility footer.
    users_count_part = (
        f" ({len(effective_active)})"
        if norm_tab == "users"
        else (f" ({int(other_count)})" if other_count is not None else "")
    )
    groups_count_part = (
        f" ({len(effective_active)})"
        if norm_tab == "groups"
        else (f" ({int(other_count)})" if other_count is not None else "")
    )
    users_tab_btn = (
        btn_primary(f"👤 Пользователи{users_count_part}", "access:view:users:0")
        if norm_tab == "users"
        else btn(f"👤 Пользователи{users_count_part}", "access:view:users:0")
    )
    groups_tab_btn = (
        btn_primary(f"👥 Группы{groups_count_part}", "access:view:groups:0")
        if norm_tab == "groups"
        else btn(f"👥 Группы{groups_count_part}", "access:view:groups:0")
    )

    rows: list[list[InlineKeyboardButton]] = [[users_tab_btn, groups_tab_btn]]

    for item_id, status in page_entries:
        if status == "owner":
            continue
        if status == "revoked":
            rows.append(
                [btn_success(f"✅ Вернуть {item_id}", f"access:restore:{kind}:{item_id}")]
            )
        else:
            rows.append(
                [btn_danger(f"🚫 Отозвать {item_id}", f"access:revoke:{kind}:{item_id}")]
            )

    if total_pages > 1:
        nav_row: list[InlineKeyboardButton] = []
        if clamped_page > 0:
            nav_row.append(btn("◀️", f"access:view:{norm_tab}:{clamped_page - 1}"))
        nav_row.append(
            btn(
                f"{clamped_page + 1}/{total_pages}",
                f"access:view:{norm_tab}:{clamped_page}",
            )
        )
        if clamped_page < total_pages - 1:
            nav_row.append(btn("▶️", f"access:view:{norm_tab}:{clamped_page + 1}"))
        rows.append(nav_row)

    rows.append(
        [
            btn("🔄 Обновить", f"access:view:{norm_tab}:{clamped_page}"),
            btn("📊 Панель", "dashboard:overview:7d"),
        ]
    )
    return text, InlineKeyboardMarkup(rows)


def render_knock_card(
    *,
    kind: str,
    target_id: int,
    actor_id: int | None,
    actor_name: str,
    username: str | None,
    chat_title: str | None,
    preview: str,
    verdict: str | None = None,
) -> str:
    """Render an unauthorized access knock notification with optional verdict."""
    norm_kind = "group" if kind == "group" else "user"
    tid = int(target_id)

    clean_actor = " ".join(str(actor_name or "").split())[:80] or "Без имени"
    clean_username = str(username or "").strip().lstrip("@")[:64]
    username_part = f" (@{esc(clean_username)})" if clean_username else ""

    clean_preview = " ".join(str(preview or "").split())
    if len(clean_preview) > 200:
        clean_preview = clean_preview[:197] + "..."
    preview_html = esc(clean_preview) if clean_preview else "<i>(без текста)</i>"

    if norm_kind == "group":
        clean_title = " ".join(str(chat_title or "").split())[:100] or "Без названия"
        if actor_id is not None:
            actor_html = (
                f"{user_link(actor_id, clean_actor)}{username_part} "
                f"({code(actor_id)})"
            )
        else:
            actor_html = f"{esc(clean_actor)}{username_part}"
        base = card(
            "🚪 Запрос доступа · Группа",
            [
                f"Группа: <b>{esc(clean_title)}</b>",
                f"Chat ID: {code(tid)}",
                f"Позвал: {actor_html}",
                f"Сообщение: {preview_html}",
            ],
        )
    else:
        link_uid = actor_id if actor_id is not None else tid
        base = card(
            "🚪 Запрос доступа · Личный чат",
            [
                f"Пользователь: {user_link(link_uid, clean_actor)}{username_part}",
                f"User ID: {code(tid)}",
                f"Сообщение: {preview_html}",
            ],
        )

    if verdict is None:
        return base
    if verdict == "allowed":
        return f"{base}\n\n✅ <b>Доступ выдан</b>"
    if verdict == "ignored":
        return f"{base}\n\n🚫 <b>Запрос проигнорирован</b>"
    if verdict == "revoked":
        return f"{base}\n\n↩️ <b>Доступ отозван</b>"
    return f"{base}\n\nℹ️ <b>{esc(verdict)}</b>"


def knock_keyboard(
    *,
    kind: str,
    target_id: int,
    verdict: str | None = None,
) -> InlineKeyboardMarkup:
    """Build stateful Allow/Ignore/Revoke + Copy ID inline buttons for a knock."""
    norm_kind = "group" if kind == "group" else "user"
    tid = int(target_id)
    copy_btn = btn_copy("📋 ID", str(tid))

    if verdict is None:
        return InlineKeyboardMarkup(
            [
                [
                    btn_success("✅ Разрешить", f"access:allow:{norm_kind}:{tid}"),
                    btn_danger("🚫 Игнорировать", f"access:ignore:{norm_kind}:{tid}"),
                ],
                [copy_btn],
            ]
        )
    if verdict == "allowed":
        return InlineKeyboardMarkup(
            [
                [
                    btn_danger("↩️ Отозвать", f"access:revoke_knock:{norm_kind}:{tid}"),
                    copy_btn,
                ]
            ]
        )
    return InlineKeyboardMarkup(
        [
            [
                btn_success("✅ Разрешить", f"access:allow:{norm_kind}:{tid}"),
                copy_btn,
            ]
        ]
    )
