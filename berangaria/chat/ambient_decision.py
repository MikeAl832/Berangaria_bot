"""Gemini Decisions ambient random-reply evaluator and probability modulator."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass

from berangaria.chat.history_rendering import extract_plain_text
from berangaria.config import (
    FULL_DEBUG_LOGS,
    RANDOM_REPLY_COOLDOWN,
    RANDOM_REPLY_DECISION_CONTEXT_MAX_AGE_SECONDS,
    RANDOM_REPLY_DECISION_CONTEXT_MESSAGES,
    RANDOM_REPLY_DECISION_FOLLOWUP_THRESHOLD,
    RANDOM_REPLY_DECISION_MAX_CHARS,
    RANDOM_REPLY_DECISION_MODE,
    RANDOM_REPLY_DECISION_STAY_OUT_THRESHOLD,
    RANDOM_REPLY_DECISION_TIMEOUT_SECONDS,
    RANDOM_REPLY_PRESENCE_SECONDS,
)
from berangaria.core import state
from berangaria.core.decisions import (
    DecisionError,
    NoulAnswer,
    evaluate_decisions,
    noul_question,
)
from berangaria.core.utils import calculate_random_reply_probability

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AmbientDecisionScores:
    stay_out: float
    good_hook: float
    implicit_followup: float


@dataclass(frozen=True)
class AmbientDecisionOutcome:
    should_reply: bool
    reason: str
    base_chance: float
    adjusted_chance: float
    scores: AmbientDecisionScores | None = None


def _last_line_preview(context_text: str, max_chars: int = 90) -> str:
    for line in reversed((context_text or "").splitlines()):
        clean = line.strip()
        if clean:
            return clean[:max_chars]
    return ""


def build_ambient_context(
    history: list[dict],
    *,
    max_messages: int,
    max_chars: int,
    current_created_at: float | None = None,
    max_age_seconds: float | None = None,
) -> tuple[str, bool]:
    """Build a compact plain-text group tail and detect recent assistant presence."""
    chat_entries = [
        entry
        for entry in (history or [])
        if entry.get("role") in {"user", "assistant"}
    ]
    if chat_entries and current_created_at is not None and max_age_seconds and max_age_seconds > 0:
        fresh_preceding: list[dict] = []
        for entry in chat_entries[:-1]:
            entry_ts = entry.get("created_at")
            if isinstance(entry_ts, (int, float)) and current_created_at - float(entry_ts) > max_age_seconds:
                continue
            fresh_preceding.append(entry)
        chat_entries = [*fresh_preceding, chat_entries[-1]]

    recent_assistant_present = any(
        entry.get("role") == "assistant"
        for entry in chat_entries[:-1][-3:]
    )

    lines: list[str] = []
    for entry in chat_entries[-max(1, max_messages) :]:
        role = entry.get("role")
        if role == "assistant":
            speaker = "Бер"
            plain = " ".join(str(entry.get("content") or "").split())
            if not plain:
                if entry.get("stickers"):
                    plain = "[отправила стикер]"
                else:
                    continue
        else:
            speaker = str(entry.get("author_name") or "Участник").strip()
            raw_content = entry.get("content", "")
            plain = " ".join(extract_plain_text(raw_content).split())
            if not plain or plain in {"(сообщение без текста)", "(без текста)"}:
                if entry.get("media_images") or "[Image description:" in str(raw_content):
                    plain = "[фото/стикер]"
                elif "[Video description:" in str(raw_content):
                    plain = "[видео]"
                elif "[Audio description:" in str(raw_content):
                    plain = "[аудио]"
                else:
                    plain = "[без текста]"
            reply_ctx = entry.get("reply_context")
            if isinstance(reply_ctx, dict) and reply_ctx.get("target_name"):
                plain = f"(в ответ на {reply_ctx['target_name']}) {plain}"
        lines.append(f"[{speaker}]: {plain[:280]}")

    if not lines:
        return "", recent_assistant_present

    # Keep the newest messages when trimming to the token/char budget.
    kept: list[str] = []
    total = 0
    for line in reversed(lines):
        added = len(line) + (1 if kept else 0)
        if kept and total + added > max_chars:
            break
        kept.append(line[:max_chars])
        total += added
    kept.reverse()
    return "\n".join(kept), recent_assistant_present


def compute_modulated_chance(
    *,
    base_chance: float,
    raw_config_base: int,
    presence_active: bool,
    recent_assistant_present: bool,
    scores: AmbientDecisionScores,
    stay_out_threshold: float,
    followup_threshold: float,
) -> tuple[float, str]:
    """Adjust the activity-based reply chance using calibrated scene scores."""
    is_followup = (
        presence_active
        and recent_assistant_present
        and scores.implicit_followup >= followup_threshold
    )
    if scores.stay_out >= stay_out_threshold and not is_followup:
        return 0.0, "stay_out"

    if is_followup:
        if scores.implicit_followup >= 0.90 and scores.stay_out < stay_out_threshold:
            return 100.0, "implicit_followup"
        return min(95.0, max(base_chance * 3.0, 85.0)), "implicit_followup"

    if scores.good_hook < 0.30:
        multiplier = 0.25
    elif scores.good_hook < 0.60:
        multiplier = 0.70 + (scores.good_hook - 0.30) / 0.30 * 0.40
    else:
        multiplier = 1.10 + (scores.good_hook - 0.60) / 0.40 * 1.40

    if scores.stay_out > 0.45:
        multiplier *= max(0.0, 1.0 - scores.stay_out)

    if raw_config_base >= 100:
        return 100.0, "always"

    adjusted = min(75.0, max(0.0, base_chance * multiplier))
    return adjusted, "modulated"


async def evaluate_ambient_scores(
    history: list[dict],
    *,
    presence_age: float | None,
    context_text: str | None = None,
) -> AmbientDecisionScores:
    """Ask Gemini Decisions whether chiming in now fits the group conversation."""
    if context_text is None:
        context_text, _ = build_ambient_context(
            history,
            max_messages=RANDOM_REPLY_DECISION_CONTEXT_MESSAGES,
            max_chars=RANDOM_REPLY_DECISION_MAX_CHARS,
        )
    if not context_text:
        return AmbientDecisionScores(stay_out=0.0, good_hook=0.0, implicit_followup=0.0)

    presence_active = (
        presence_age is not None
        and RANDOM_REPLY_PRESENCE_SECONDS > 0
        and presence_age < RANDOM_REPLY_PRESENCE_SECONDS
    )
    presence_line = (
        "Статус Бер: недавно участвовала в этом чате."
        if presence_active
        else "Статус Бер: давно молчала в этом чате."
    )
    input_text = (
        "Бер (Берангария) — остроумный участник группового чата Telegram, но не "
        "должна лезть в каждый разговор.\n"
        f"{presence_line}\n\n"
        f"Последние сообщения (нижнее — самое свежее):\n{context_text}"
    )
    questions = {
        "should_stay_out": noul_question(
            "Should Ber stay silent and NOT chime in on the latest message?",
            true_description=(
                "Private 1-on-1 exchange between two people, serious personal venting, "
                "practical logistics/scheduling ('встретимся в 7 у метро'), or a remark "
                "where an uninvited bot reply would feel intrusive."
            ),
            false_description=(
                "Open group chatter, joke, hot take, media/meme, or topic open to everyone."
            ),
        ),
        "good_hook": noul_question(
            "Does the latest message give Ber a natural, fun, or witty opening "
            "for a short comment or sticker as a group peer?",
            true_description=(
                "Strong conversational hook: meme, funny/absurd claim, hot take, "
                "relatable remark, or interesting observation."
            ),
            false_description=(
                "Dry status update, dull routine message, or nothing worth commenting on."
            ),
        ),
        "implicit_followup": noul_question(
            "Even without @mention or Telegram reply, is the latest message clearly "
            "continuing or reacting to what Ber just said?",
            true_description=(
                "Directly answers Ber's last message, pushes back on it, or laughs/reacts "
                "straight to Ber."
            ),
            false_description="Addressed to other humans or starting an unrelated topic.",
        ),
    }

    response = await evaluate_decisions(
        input_text=input_text,
        questions=questions,
        timeout=RANDOM_REPLY_DECISION_TIMEOUT_SECONDS,
        label="ambient_reply",
    )

    def _prob(key: str, default: float = 0.0) -> float:
        ans = response.answers.get(key)
        return ans.probability if isinstance(ans, NoulAnswer) else default

    return AmbientDecisionScores(
        stay_out=_prob("should_stay_out"),
        good_hook=_prob("good_hook"),
        implicit_followup=_prob("implicit_followup"),
    )


async def decide_ambient_reply(
    *,
    chat_id: int,
    activity_token: int | None,
    previous_history: list[dict],
    history_with_current: list[dict],
    current_created_at: float | None,
    mode: str | None = None,
) -> AmbientDecisionOutcome:
    """Combine the activity formula with Gemini Decisions in the configured mode."""
    effective_mode = (mode or RANDOM_REPLY_DECISION_MODE).strip().lower()
    raw_base = state.random_reply_chance
    if raw_base <= 0:
        return AmbientDecisionOutcome(False, "disabled", 0.0, 0.0)
    if not state.is_latest_group_activity(chat_id, activity_token):
        return AmbientDecisionOutcome(False, "stale", 0.0, 0.0)

    current_time = time.monotonic()
    last_reply = state.random_reply_cooldown.get(chat_id, 0)
    if current_time - last_reply < RANDOM_REPLY_COOLDOWN:
        return AmbientDecisionOutcome(False, "cooldown", 0.0, 0.0)

    presence_age = state.get_bot_presence_age(chat_id, now=current_time)
    probability = calculate_random_reply_probability(
        previous_history,
        current_created_at=current_created_at,
        base_chance=raw_base,
        presence_age_seconds=presence_age,
    )
    presence_active = (
        presence_age is not None
        and RANDOM_REPLY_PRESENCE_SECONDS > 0
        and presence_age < RANDOM_REPLY_PRESENCE_SECONDS
    )

    if effective_mode == "off":
        selected = random.random() * 100 < probability.chance  # nosec B311
        return AmbientDecisionOutcome(
            selected, "formula", probability.chance, probability.chance
        )

    context_text, recent_assistant_present = build_ambient_context(
        history_with_current,
        max_messages=RANDOM_REPLY_DECISION_CONTEXT_MESSAGES,
        max_chars=RANDOM_REPLY_DECISION_MAX_CHARS,
        current_created_at=current_created_at,
        max_age_seconds=RANDOM_REPLY_DECISION_CONTEXT_MAX_AGE_SECONDS,
    )

    if effective_mode == "gate":
        base_selected = random.random() * 100 < probability.chance  # nosec B311
        if not base_selected:
            return AmbientDecisionOutcome(
                False, "formula_skip", probability.chance, probability.chance
            )
        try:
            scores = await evaluate_ambient_scores(
                history_with_current,
                presence_age=presence_age,
                context_text=context_text,
            )
        except (DecisionError, TimeoutError) as exc:
            logger.warning(
                "⚠️ [yellow]Ambient Decisions fallback (gate, chat=%s):[/] %s",
                chat_id,
                exc,
            )
            return AmbientDecisionOutcome(
                True, "fallback_allow", probability.chance, probability.chance
            )
        is_followup = (
            presence_active
            and recent_assistant_present
            and scores.implicit_followup >= RANDOM_REPLY_DECISION_FOLLOWUP_THRESHOLD
        )
        if scores.stay_out >= RANDOM_REPLY_DECISION_STAY_OUT_THRESHOLD and not is_followup:
            gate_selected, gate_reason, gate_adj = False, "stay_out", 0.0
        elif scores.good_hook < 0.35 and not is_followup:
            gate_selected, gate_reason, gate_adj = False, "weak_hook", 0.0
        else:
            gate_selected, gate_reason, gate_adj = True, "gate_allow", probability.chance
        if FULL_DEBUG_LOGS:
            logger.debug(
                "🎲 Ambient[gate]: base=%.2f%% stay_out=%.2f hook=%.2f "
                "followup=%.2f reason=%s selected=%s chat=%s msg=%r",
                probability.chance,
                scores.stay_out,
                scores.good_hook,
                scores.implicit_followup,
                gate_reason,
                gate_selected,
                chat_id,
                _last_line_preview(context_text),
            )
        else:
            logger.debug(
                "🎲 Ambient[gate]: base=%.2f%% stay_out=%.2f hook=%.2f "
                "followup=%.2f reason=%s selected=%s chat=%s",
                probability.chance,
                scores.stay_out,
                scores.good_hook,
                scores.implicit_followup,
                gate_reason,
                gate_selected,
                chat_id,
            )
        return AmbientDecisionOutcome(
            gate_selected, gate_reason, probability.chance, gate_adj, scores
        )

    if effective_mode == "shadow":
        scores = None
        try:
            scores = await evaluate_ambient_scores(
                history_with_current,
                presence_age=presence_age,
                context_text=context_text,
            )
        except (DecisionError, TimeoutError) as exc:
            logger.debug("🎲 Ambient shadow error (chat=%s): %s", chat_id, exc)
        selected = random.random() * 100 < probability.chance  # nosec B311
        logger.info(
            "🎲 Ambient[shadow]: base=%.2f%% selected=%s scores=%s chat=%s",
            probability.chance,
            selected,
            scores,
            chat_id,
        )
        return AmbientDecisionOutcome(
            selected, "shadow", probability.chance, probability.chance, scores
        )

    # Default: "modulate"
    try:
        scores = await evaluate_ambient_scores(
            history_with_current,
            presence_age=presence_age,
            context_text=context_text,
        )
    except (DecisionError, TimeoutError) as exc:
        logger.warning(
            "⚠️ [yellow]Ambient Decisions fallback (modulate, chat=%s):[/] %s",
            chat_id,
            exc,
        )
        selected = random.random() * 100 < probability.chance  # nosec B311
        return AmbientDecisionOutcome(
            selected, "fallback", probability.chance, probability.chance
        )

    adjusted, reason = compute_modulated_chance(
        base_chance=probability.chance,
        raw_config_base=raw_base,
        presence_active=presence_active,
        recent_assistant_present=recent_assistant_present,
        scores=scores,
        stay_out_threshold=RANDOM_REPLY_DECISION_STAY_OUT_THRESHOLD,
        followup_threshold=RANDOM_REPLY_DECISION_FOLLOWUP_THRESHOLD,
    )
    selected = random.random() * 100 < adjusted  # nosec B311
    if FULL_DEBUG_LOGS:
        logger.debug(
            "🎲 Ambient[modulate]: base=%.2f%% adj=%.2f%% stay_out=%.2f hook=%.2f "
            "followup=%.2f reason=%s selected=%s chat=%s msg=%r",
            probability.chance,
            adjusted,
            scores.stay_out,
            scores.good_hook,
            scores.implicit_followup,
            reason,
            selected,
            chat_id,
            _last_line_preview(context_text),
        )
    else:
        logger.debug(
            "🎲 Ambient[modulate]: base=%.2f%% adj=%.2f%% stay_out=%.2f hook=%.2f "
            "followup=%.2f reason=%s selected=%s chat=%s",
            probability.chance,
            adjusted,
            scores.stay_out,
            scores.good_hook,
            scores.implicit_followup,
            reason,
            selected,
            chat_id,
        )
    return AmbientDecisionOutcome(
        selected, reason, probability.chance, adjusted, scores
    )
