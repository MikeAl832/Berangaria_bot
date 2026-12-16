"""Async REST client for the Gemini Decisions API (`gemini-decision-1`)."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx

from berangaria.config import (
    GEMINI_API_KEY,
    GEMINI_DECISION_MODEL,
    GEMINI_DECISION_TIMEOUT_SECONDS,
)
from berangaria.core.http_pool import get_async_client, is_async_client_patched

logger = logging.getLogger(__name__)

GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


class DecisionError(RuntimeError):
    """Base error for Gemini Decisions API failures."""


class DecisionTransientError(DecisionError):
    """Retryable network, quota, timeout, or malformed response failure."""


class DecisionBlockedError(DecisionError):
    """Input was blocked by Gemini safety/content filters."""


@dataclass(frozen=True)
class DecisionUsage:
    input_tokens: int | None = None


@dataclass(frozen=True)
class NoulAnswer:
    probability: float
    confidence: float


@dataclass(frozen=True)
class ChoiceAnswer:
    choice: str
    probabilities: dict[str, float]
    confidence: float


@dataclass(frozen=True)
class ScoreAnswer:
    score: float
    probabilities: dict[str, float]
    confidence: float


DecisionAnswer = NoulAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True)
class DecisionResponse:
    answers: dict[str, DecisionAnswer]
    usage: DecisionUsage


def _parse_finite_float(value: object, *, field: str, q_key: str) -> float:
    if isinstance(value, bool):
        raise DecisionTransientError(
            f"в ответе Decisions API для {q_key!r} поле {field} имеет тип bool"
        )
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise DecisionTransientError(
            f"в ответе Decisions API для {q_key!r} некорректное поле {field}: {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise DecisionTransientError(
            f"в ответе Decisions API для {q_key!r} нефинитное поле {field}: {value!r}"
        )
    return number


def _parse_probability(value: object, *, field: str, q_key: str) -> float:
    return max(0.0, min(1.0, _parse_finite_float(value, field=field, q_key=q_key)))


def _normalize_model_name(model: str | None) -> str:
    clean = (model or "").strip()
    if not clean:
        return "models/gemini-decision-1"
    if clean.startswith("models/"):
        return clean
    return f"models/{clean}"


def noul_question(
    instructions: str,
    *,
    true_description: str | None = None,
    false_description: str | None = None,
) -> dict[str, Any]:
    """Build a binary (`noul`) decision question payload."""
    question: dict[str, Any] = {
        "type": "noul",
        "instructions": instructions,
    }
    criteria: dict[str, str] = {}
    if true_description:
        criteria["true_description"] = true_description
    if false_description:
        criteria["false_description"] = false_description
    if criteria:
        question["criteria"] = criteria
    return question


def choice_question(instructions: str, criteria: dict[str, str]) -> dict[str, Any]:
    """Build a mutually-exclusive single-select (`choice`) decision question."""
    if not (2 <= len(criteria) <= 255):
        raise ValueError(
            f"choice_question требует от 2 до 255 вариантов (получено {len(criteria)})"
        )
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": dict(criteria),
    }


def _parse_answer(q_key: str, raw: object) -> DecisionAnswer:
    if not isinstance(raw, dict):
        raise DecisionTransientError(
            f"ответ Decisions API для {q_key!r} не является объектом"
        )
    q_type = str(raw.get("type") or "").strip().lower()
    if q_type == "noul" or (not q_type and ("noul" in raw or "probability" in raw)):
        raw_prob = raw.get("noul") if "noul" in raw else raw.get("probability")
        if raw_prob is None:
            raise DecisionTransientError(f"в NoulAnswer {q_key!r} нет вероятности")
        prob = _parse_probability(raw_prob, field="noul", q_key=q_key)
        conf_raw = raw.get("confidence")
        conf = (
            _parse_probability(conf_raw, field="confidence", q_key=q_key)
            if conf_raw is not None
            else max(prob, 1.0 - prob)
        )
        return NoulAnswer(probability=prob, confidence=conf)

    if q_type == "choice" or (not q_type and ("choice" in raw or "selected" in raw)):
        selected = raw.get("choice") if "choice" in raw else raw.get("selected")
        if not isinstance(selected, str) or not selected:
            raise DecisionTransientError(f"в ChoiceAnswer {q_key!r} нет choice")
        probs_raw = raw.get("probabilities")
        probs: dict[str, float] = {}
        if probs_raw is not None:
            if not isinstance(probs_raw, dict):
                raise DecisionTransientError(
                    f"в ChoiceAnswer {q_key!r} поле probabilities не является объектом"
                )
            probs = {
                str(k): _parse_probability(
                    v, field=f"probabilities[{k!r}]", q_key=q_key
                )
                for k, v in probs_raw.items()
            }
        conf_raw = raw.get("confidence")
        conf = (
            _parse_probability(conf_raw, field="confidence", q_key=q_key)
            if conf_raw is not None
            else probs.get(selected, 0.0)
        )
        return ChoiceAnswer(choice=selected, probabilities=probs, confidence=conf)

    if q_type == "score" or (not q_type and "score" in raw):
        raw_score = raw.get("score")
        score_val = _parse_finite_float(raw_score, field="score", q_key=q_key)
        probs_raw = raw.get("probabilities")
        probs = {}
        if probs_raw is not None:
            if not isinstance(probs_raw, dict):
                raise DecisionTransientError(
                    f"в ScoreAnswer {q_key!r} поле probabilities не является объектом"
                )
            probs = {
                str(k): _parse_probability(
                    v, field=f"probabilities[{k!r}]", q_key=q_key
                )
                for k, v in probs_raw.items()
            }
        conf_raw = raw.get("confidence")
        conf = (
            _parse_probability(conf_raw, field="confidence", q_key=q_key)
            if conf_raw is not None
            else max(probs.values(), default=0.0)
        )
        return ScoreAnswer(score=score_val, probabilities=probs, confidence=conf)

    raise DecisionTransientError(
        f"неизвестный тип ответа Decisions API для {q_key!r}: {q_type!r}"
    )


def _extract_input_tokens(data: dict[str, Any]) -> int | None:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = data.get("usageMetadata")
    if not isinstance(usage, dict):
        return None
    for key in (
        "total_input_tokens",
        "inputTokenCount",
        "initial_input_tokens",
        "promptTokenCount",
    ):
        val = usage.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return None


async def evaluate_decisions(
    *,
    input_text: str,
    questions: dict[str, dict[str, Any]],
    model: str | None = None,
    timeout: float | None = None,
    label: str = "decision",
) -> DecisionResponse:
    """Evaluate bounded decision questions against a shared input via REST."""
    if not questions:
        raise ValueError("questions не должен быть пустым")
    if not (GEMINI_API_KEY or "").strip():
        raise DecisionTransientError("GEMINI_API_KEY не установлен")

    normalized_model = _normalize_model_name(model or GEMINI_DECISION_MODEL)
    effective_timeout = (
        float(timeout)
        if timeout is not None
        else float(GEMINI_DECISION_TIMEOUT_SECONDS)
    )
    payload = {
        "model": normalized_model,
        "input": input_text,
        "questions": questions,
    }
    headers = {
        "x-goog-api-key": GEMINI_API_KEY.strip(),
        "Content-Type": "application/json",
    }

    started_at = time.perf_counter()
    try:
        if is_async_client_patched(httpx):
            async with httpx.AsyncClient(timeout=effective_timeout) as client:
                response = await client.post(
                    GEMINI_DECISIONS_URL,
                    json=payload,
                    headers=headers,
                )
        else:
            client = get_async_client("gemini")
            response = await client.post(
                GEMINI_DECISIONS_URL,
                json=payload,
                headers=headers,
                timeout=effective_timeout,
            )
    except (httpx.TimeoutException, TimeoutError) as exc:
        raise DecisionTransientError(
            f"Decisions API timeout ({label}): {exc}"
        ) from exc
    except httpx.HTTPError as exc:
        raise DecisionTransientError(
            f"Decisions API сетевая ошибка ({label}): {exc}"
        ) from exc
    elapsed_ms = (time.perf_counter() - started_at) * 1000.0

    status = response.status_code
    if status in (408, 409, 429) or 500 <= status < 600:
        raise DecisionTransientError(
            f"Decisions API HTTP {status} ({label}): {response.text[:200]}"
        )
    if status >= 400:
        raise DecisionError(
            f"Decisions API HTTP {status} ({label}): {response.text[:200]}"
        )

    try:
        data = response.json()
    except Exception as exc:
        raise DecisionTransientError(
            f"Decisions API вернул невалидный JSON ({label}): {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise DecisionTransientError(
            f"ответ Decisions API не является JSON-объектом ({label})"
        )

    prompt_feedback = data.get("prompt_feedback") or data.get("promptFeedback")
    if isinstance(prompt_feedback, dict):
        block_reason = prompt_feedback.get("block_reason") or prompt_feedback.get(
            "blockReason"
        )
        if block_reason:
            raise DecisionBlockedError(
                f"Decisions API заблокировал вход ({label}): {block_reason}"
            )

    raw_answers = data.get("answers")
    if not isinstance(raw_answers, dict) or not raw_answers:
        raise DecisionTransientError(
            f"в ответе Decisions API отсутствуют answers ({label})"
        )

    answers: dict[str, DecisionAnswer] = {
        str(q_key): _parse_answer(str(q_key), raw_val)
        for q_key, raw_val in raw_answers.items()
    }
    usage = DecisionUsage(input_tokens=_extract_input_tokens(data))
    logger.debug(
        "⚖️ Decisions[%s]: model=%s, questions=%d, input_tokens=%s, latency=%.0fms",
        label,
        normalized_model,
        len(questions),
        usage.input_tokens if usage.input_tokens is not None else "?",
        elapsed_ms,
    )
    return DecisionResponse(answers=answers, usage=usage)
