"""Строгий fail-closed пайплайн долговременной памяти."""

import asyncio
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, replace
from typing import Protocol

import httpx

from berangaria.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_API_URL,
    FULL_DEBUG_LOGS,
    MEM0_LLM_MODEL,
    MEMORY_INTAKE_GATE_ENABLED,
    MEMORY_INTAKE_THRESHOLD,
    MEMORY_QUEUE_BATCH_SIZE,
    MEMORY_VERIFIER_PROVIDER,
    MEMORY_VERIFY_KEY_THRESHOLD,
    MEMORY_VERIFY_PRIVACY_THRESHOLD,
    MEMORY_VERIFY_THRESHOLD,
)
from berangaria.core import state
from berangaria.core.decisions import (
    ChoiceAnswer,
    DecisionBlockedError,
    DecisionError,
    NoulAnswer,
    choice_question,
    evaluate_decisions,
    noul_question,
)
from berangaria.core.http_pool import get_async_client, is_async_client_patched
from berangaria.core.utils import strip_tiktok_urls_preserving_whitespace
from berangaria.memory import store as memory_store

logger = logging.getLogger(__name__)
_worker_task: asyncio.Task[None] | None = None
_processing_lock = asyncio.Lock()


_FACT_KEY_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,79}$")
_SENSITIVE_RE = re.compile(
    r"\b(?:парол\w*|токен\w*|api[ _-]?key|secret\w*|паспорт\w*|"
    # `адрес`/`улиц` без \w*: иначе «адресую» и «улица моего детства»
    # блокируют факт, не имея отношения к месту жительства.
    r"адрес(?:а|у|е|ом|ов|ах)?|улиц(?:а|ы|у|е|ой)|проспект\w*|переул\w*|шоссе|"
    r"бульвар\w*|набережн\w*|площад\w*|квартир\w*|корпус\w*|банковск\w*|"
    r"кредитн\w*|зарплат\w*|доход\w*|ипотек\w*|"
    # `долг\w*` ловило «долгий», `сч[её]т\w*` — «счётчик».
    r"долг(?:а|у|и|ов|ам|ах)?|сч[её]т(?:а|у|е|ом|ов|ах)?|"
    r"iban|кошел\w*|cvv|диагноз\w*|медицин\w*|лечение\w*|"
    r"болезн\w*|диабет\w*|онколог\w*|астм\w*|вич|спид|"
    r"депресс\w*|беремен\w*|инвалид\w*|психиатр\w*|снилс|инн|"
    # `телефон\w*` ловило «телефонный», `религи\w*` — «религиозный праздник».
    r"телефон(?:а|у|е|ом|ов|ы|ах)?|e-?mail|электронн\w+\s+почт\w*|"
    r"политическ\w*|религи(?:я|и|ю|ей)|ориентац\w*)\b"
    # Карта — только в платёжном смысле. Голое `карт\w*` блокировало картошку,
    # картину, карточную игру и картографию, то есть обычную бытовую речь.
    # `рак` убран как омоним (рак-отшельник): онкология покрыта `онколог\w*`.
    r"|\b(?:банковск\w*|кредитн\w*|дебетов\w*|зарплатн\w*|платёжн\w*|платежн\w*)\s+карт\w*"
    r"|\bкарт(?:а|ы|е|у|ой|ах)\b[^.!?]{0,40}?\d{4}"
    r"|\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}"
    r"|\b(?:дом|д\.)\s*\d+",
    re.IGNORECASE,
)
_UNCERTAIN_RE = re.compile(
    # Кавычки убраны: это пунктуация, а не модальность. Голые `"«»` отклоняли
    # ровно те факты, ради которых память и нужна — «любимый напиток
    # „Тархун-77“», «работаю в „Яндексе“», — потому что название в кавычках
    # ничего не говорит о неуверенности автора.
    # Временные дейксисы (`сейчас`, `вчера`, `сегодня`, `завтра`), `думаю` и
    # `если` тоже убраны: в живой речи люди постоянно пишут «я сейчас работаю
    # на Rust», «вчера взял RTX 5070 Ti» или «если честно, люблю джаз».
    # Семантическую устойчивость проверяет GeminiDecisionMemoryVerifier.
    r"(?:\b(?:кажется|наверно|наверное|возможно|хочу|хотел\w*|планир\w*|"
    r"собира\w*ся|попробую|наде\w*|мечта\w*|когда-нибудь|"
    r"может|было бы|хотелось бы|не уверен\w*)\b|\?)",
    re.IGNORECASE,
)
# `(?<=[.!?…])\s+` оставляет знак конца внутри предложения: вопрос обязан
# по-прежнему ловиться как вопрос.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


class MemoryTransientError(RuntimeError):
    """Временная ошибка, при которой исходник надо повторить позже."""


class MemoryCandidateRejected(ValueError):
    """Кандидат нарушает политику памяти и не должен повторяться."""


@dataclass(frozen=True)
class MemoryCandidate:
    fact: str
    source_quote: str
    fact_key: str


@dataclass(frozen=True)
class VerifiedMemoryFact:
    fact: str
    source_quote: str
    fact_key: str
    reason: str


@dataclass(frozen=True)
class MemoryDiscard:
    reason: str


@dataclass(frozen=True)
class MemoryProcessReport:
    processed: int = 0
    approved: int = 0
    discarded: int = 0
    retried: int = 0
    dead_lettered: int = 0


@dataclass(frozen=True)
class _StagedMemoryWrite:
    fact: VerifiedMemoryFact
    previous: state.MemoryFactRecord | None
    mem0_id: str


class MemoryIntakeGate(Protocol):
    async def should_extract(self, source: state.MemorySourceRecord) -> tuple[bool, str]: ...


class MemoryExtractor(Protocol):
    async def extract(self, source: state.MemorySourceRecord) -> list[MemoryCandidate]: ...


class MemoryVerifier(Protocol):
    async def verify(
        self, source: state.MemorySourceRecord, candidate: MemoryCandidate
    ) -> VerifiedMemoryFact | MemoryDiscard: ...


class ApprovedFactStore(Protocol):
    async def reconcile(self, source: state.MemorySourceRecord) -> None: ...

    async def save(self, source: state.MemorySourceRecord, fact: VerifiedMemoryFact) -> str: ...

    async def replace(
        self,
        memory_id: str,
        source: state.MemorySourceRecord,
        fact: VerifiedMemoryFact,
    ) -> str: ...

    async def delete(self, memory_id: str) -> None: ...

    async def restore(self, previous: state.MemoryFactRecord) -> None: ...


# Единые лимиты длины сообщения и контекста для всех стадий памяти
# (intake gate, extractor, verifier), чтобы экстрактор не мог извлечь факт из
# хвоста текста, который не видят intake/verifier. 4000 символов покрывает
# стандартное сообщение Telegram (до 4096) и остаётся в рамках квоты Decisions API.
MEMORY_SOURCE_MAX_CHARS = 4000
MEMORY_CONTEXT_MAX_CHARS = 600


def _prepare_source_text(text: str | None) -> str:
    """Удаляет TikTok-ссылки и применяет общий лимит длины ко всем стадиям памяти."""
    return strip_tiktok_urls_preserving_whitespace(text)[:MEMORY_SOURCE_MAX_CHARS].strip()


def _prepare_context_text(text: str | None) -> str:
    """Удаляет TikTok-ссылки и применяет общий лимит контекста ко всем стадиям памяти."""
    return strip_tiktok_urls_preserving_whitespace(text)[:MEMORY_CONTEXT_MAX_CHARS].strip()


def _normalise_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in _SENTENCE_BOUNDARY_RE.finditer(text):
        spans.append((start, boundary.start()))
        start = boundary.end()
    spans.append((start, len(text)))
    return [(begin, end) for begin, end in spans if end > begin]


def _claim_context(source_text: str, quote: str) -> str:
    """Предложения источника, из которых взята доказательная цитата.

    Модальный маркер отменяет факт, только когда стоит рядом с самим
    утверждением. По всему сообщению эта проверка ловила соседние фразы:
    «бер, как дела? кстати я живу в Питере» теряло полностью пригодный факт
    из-за вопроса, адресованного боту. Цитату при этом всё равно нельзя
    сузить до безопасного куска — предложение вокруг неё берётся целиком,
    поэтому «Надеюсь переехать в Казань» с цитатой «переехать в Казань»
    по-прежнему отклоняется.
    """
    needle = quote.strip()
    start = source_text.find(needle)
    if not needle or start < 0:
        return source_text
    end = start + len(needle)
    picked = [
        source_text[begin:stop]
        for begin, stop in _sentence_spans(source_text)
        if begin < end and stop > start
    ]
    return " ".join(picked) if picked else source_text


def _parse_json_response(data: object) -> dict:
    if not isinstance(data, dict):
        raise MemoryTransientError("ответ DeepSeek не является объектом")
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise MemoryTransientError("в ответе DeepSeek нет message.content") from exc
    if not isinstance(content, str):
        raise MemoryTransientError("message.content DeepSeek не является строкой")
    finish_reason = str(choice.get("finish_reason") or "unknown")
    if finish_reason == "length":
        raise MemoryTransientError(
            f"DeepSeek обрезал JSON (content_len={len(content)})"
        )
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if not content:
        raise MemoryTransientError(
            f"DeepSeek вернул пустой JSON (finish_reason={finish_reason})"
        )
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise MemoryTransientError(
            "DeepSeek вернул невалидный JSON "
            f"(finish_reason={finish_reason}, content_len={len(content)}, "
            f"line={exc.lineno}, column={exc.colno})"
        ) from exc
    if not isinstance(parsed, dict):
        raise MemoryTransientError("JSON DeepSeek должен быть объектом")
    return parsed


async def _deepseek_json(*, system: str, user: str, max_tokens: int) -> dict:
    payload = {
        "model": MEM0_LLM_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        if is_async_client_patched(httpx):
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    DEEPSEEK_API_URL, json=payload, headers=headers
                )
        else:
            client = get_async_client("deepseek")
            response = await client.post(
                DEEPSEEK_API_URL,
                json=payload,
                headers=headers,
                timeout=30.0,
            )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        raise MemoryTransientError(f"DeepSeek недоступен: {exc}") from exc
    return _parse_json_response(data)


def _snap_quote_case(source_text: str, quote: str) -> str:
    """Restore exact source casing when the model only altered letter case."""
    clean_quote = quote.strip()
    if not clean_quote or clean_quote in source_text:
        return clean_quote
    lowered_source = source_text.lower()
    lowered_quote = clean_quote.lower()
    if len(lowered_source) == len(source_text) and len(lowered_quote) == len(clean_quote):
        idx = lowered_source.find(lowered_quote)
        if idx >= 0:
            return source_text[idx : idx + len(clean_quote)]
    return clean_quote


def _list_subject_facts_safe(scope: str, subject_id: str) -> list[state.MemoryFactRecord]:
    try:
        facts = state.list_memory_facts(scope)
    except sqlite3.OperationalError:
        return []
    return [item for item in facts if item.subject_id == subject_id]


class GeminiDecisionIntakeGate:
    """Быстрый pre-filter на gemini-decision-1, отсеивающий шум до DeepSeek."""

    async def should_extract(self, source: state.MemorySourceRecord) -> tuple[bool, str]:
        model_text = _prepare_source_text(source.text)
        if not model_text:
            return False, "после удаления TikTok-ссылок не осталось текста"

        parts = [f"Автор сообщения: {source.author_name}"]
        clean_ctx = _prepare_context_text(source.context_text)
        if clean_ctx:
            parts.append(
                f"Контекст перед сообщением (только для понимания смысла):\n{clean_ctx}"
            )
        parts.append(f"Сообщение автора:\n{model_text}")
        input_text = "\n\n".join(parts)

        questions = {
            "has_personal_fact": noul_question(
                "Does the author's message (interpreted with the optional preceding context) "
                "state any durable personal fact, preference, habit, hobby, job, skill, hardware, "
                "pet, city/country of residence, or ongoing personal project about the author themselves?",
                true_description=(
                    "The author asserts or confirms something lasting and personal about themselves "
                    "(including short direct answers like 'Python' when asked what they code in)."
                ),
                false_description=(
                    "Pure small talk, filler ('ок', 'лол', 'хз'), jokes/banter without real info, "
                    "questions without self-disclosure, facts solely about other people or the bot, "
                    "or fleeting one-off actions."
                ),
            )
        }
        try:
            response = await evaluate_decisions(
                input_text=input_text,
                questions=questions,
                label="memory_intake",
            )
        except DecisionBlockedError:
            return False, "intake blocked"
        except DecisionError as exc:
            raise MemoryTransientError(f"intake gate недоступен: {exc}") from exc

        answer = response.answers.get("has_personal_fact")
        if not isinstance(answer, NoulAnswer):
            raise MemoryTransientError("intake gate не вернул NoulAnswer")
        threshold = MEMORY_INTAKE_THRESHOLD
        passed = answer.probability >= threshold
        if FULL_DEBUG_LOGS:
            preview = " ".join(model_text.split())[:90]
            logger.debug(
                "🧠 MemoryIntake[decisions]: source_id=%s scope=%s author=%s "
                "p=%.2f thr=%.2f decision=%s has_ctx=%s text=%r",
                source.id,
                source.scope,
                source.author_name,
                answer.probability,
                threshold,
                "PASS" if passed else "SKIP",
                bool(clean_ctx),
                preview,
            )
        else:
            logger.debug(
                "🧠 MemoryIntake[decisions]: source_id=%s scope=%s p=%.2f thr=%.2f decision=%s",
                source.id,
                source.scope,
                answer.probability,
                threshold,
                "PASS" if passed else "SKIP",
            )
        if passed:
            return True, f"intake ok (p={answer.probability:.2f})"
        return False, f"intake skip (p={answer.probability:.2f}<{threshold:.2f})"


class DeepSeekMemoryExtractor:
    _PROMPT = """Ты — offline-модуль долговременной памяти для Telegram-бота Бер
(Berangaria): острый участник беседы в личке или группе. Ты не Бер и не чат-бот:
ты не отвечаешь людям. По одному исходному сообщению ты предлагаешь кандидатов
фактов, которые Бер сможет потом уместно вспомнить про автора этого сообщения
в том же чате.

Верни JSON-объект ровно формата
{\"candidates\":[{\"fact\":\"...\",\"source_quote\":\"...\",\"fact_key\":\"...\"}]}.

Правила:
- Сохраняй только ясные устойчивые самоутверждения автора о себе.
- Автор — поле author_name во входе; не путай его с именами внутри текста сообщения.
- Поле `recent_context` (если передано) служит ТОЛЬКО для понимания коротких ответов
  и эллипсисов (например: вопрос «На чём пишешь?» + ответ «На Python» ->
  «Миша пишет на Python»). Никогда не извлекай факты, которых нет в `text`, и не
  переноси сведения о других участниках из `recent_context`.
- `fact` обязан содержать author_name дословно (как во входе), от третьего лица:
  «Миша использует RTX 5070 Ti». Нельзя: «пользователь…», «автор…», «я…».
- Не сохраняй планы, временные состояния, вопросы, желания, догадки, цитаты, иронию,
  сведения о других людях, групповые «мы», секреты, адреса, документы, финансовые и
  медицинские данные, а также медиа или мета про бота.
- `source_quote` обязан быть дословной подстрокой поля `text` (никогда из `recent_context`).
- `fact_key` — стабильный ASCII-ключ свойства, например `hardware.gpu` или
  `preferences.music`. Если в `existing_fact_keys` уже есть ключ для этого свойства,
  обязательно переиспользуй его.
- Если подходящих фактов нет, верни пустой список. Ничего не додумывай.
"""

    async def extract(self, source: state.MemorySourceRecord) -> list[MemoryCandidate]:
        model_text = _prepare_source_text(source.text)
        if not model_text:
            return []
        existing_fact_keys = sorted(
            {item.fact_key for item in _list_subject_facts_safe(source.scope, source.author_id)}
        )[:60]
        payload_obj: dict[str, object] = {
            "author_name": source.author_name,
            "scope": source.scope,
            "source_message_id": source.message_id,
            "text": model_text,
        }
        clean_ctx = _prepare_context_text(source.context_text)
        if clean_ctx:
            payload_obj["recent_context"] = clean_ctx
        if existing_fact_keys:
            payload_obj["existing_fact_keys"] = existing_fact_keys
        payload = json.dumps(payload_obj, ensure_ascii=False)
        data = await _deepseek_json(system=self._PROMPT, user=payload, max_tokens=600)
        raw_candidates = data.get("candidates")
        if not isinstance(raw_candidates, list):
            raise MemoryTransientError("extractor не вернул candidates[]")
        candidates: list[MemoryCandidate] = []
        for item in raw_candidates:
            if not isinstance(item, dict):
                raise MemoryTransientError("extractor вернул некорректный кандидат")
            fact = item.get("fact")
            quote = item.get("source_quote")
            fact_key = item.get("fact_key")
            if not all(isinstance(value, str) for value in (fact, quote, fact_key)):
                raise MemoryTransientError("кандидат extractor'а имеет неверные поля")
            snapped_quote = _snap_quote_case(source.text, quote)
            candidates.append(
                MemoryCandidate(fact.strip(), snapped_quote, fact_key.strip())
            )
        return candidates


class GeminiDecisionMemoryVerifier:
    """Кросс-семейный fail-closed verifier на gemini-decision-1."""

    async def verify(
        self, source: state.MemorySourceRecord, candidate: MemoryCandidate
    ) -> VerifiedMemoryFact | MemoryDiscard:
        model_text = _prepare_source_text(source.text)
        if not model_text:
            return MemoryDiscard("после удаления TikTok-ссылок не осталось текста")

        existing_facts = _list_subject_facts_safe(source.scope, source.author_id)[-60:]
        clean_ctx = _prepare_context_text(source.context_text)

        parts = [
            f"Автор сообщения: {source.author_name}",
            f"Сообщение автора:\n{model_text}",
        ]
        if clean_ctx:
            parts.append(f"Контекст перед сообщением:\n{clean_ctx}")
        parts.append(
            "Кандидат факта для проверки:\n"
            f"- fact: {candidate.fact}\n"
            f"- source_quote: {candidate.source_quote}\n"
            f"- fact_key: {candidate.fact_key}"
        )
        input_text = "\n\n".join(parts)

        questions: dict[str, dict[str, object]] = {
            "is_self_assertion": noul_question(
                "Does the author (Автор сообщения) directly assert this fact about themselves, "
                "rather than about another person, a group ('мы'), the bot, or a third-party quote?",
                true_description="Direct first-person self-statement by the author.",
                false_description="About someone else, a group, a quote, or ambiguous attribution.",
            ),
            "is_durable": noul_question(
                "Is the candidate fact a durable, long-term personal trait, preference, habit, "
                "skill, profession, hardware/setup, pet, residence city, or ongoing project?",
                true_description="Lasting personal fact still useful days or months later.",
                false_description="Fleeting mood, one-off errand, short-term plan, wish, or temporary status.",
            ),
            "is_sincere_and_clear": noul_question(
                "Is the author's claim itself sincere and plausible rather than obvious sarcasm, "
                "absurd bragging, irony, guesswork, or an unanswered question? Note: playful or "
                "joking banter in preceding context messages does NOT make a straightforward, "
                "realistic self-statement insincere.",
                true_description=(
                    "Realistic, straightforward statement meant seriously even in casual chat."
                ),
                false_description=(
                    "Clearly sarcastic, absurd/impossible, joking hyperbole, hypothetical, or uncertain."
                ),
            ),
            "is_supported": noul_question(
                "Does the author's message (with the optional context) accurately and completely "
                "support the candidate fact without hallucination or unstated extrapolation?",
                true_description="Candidate fact faithfully reflects what the author actually stated.",
                false_description="Distorts, overreaches, or invents details not stated by the author.",
            ),
            "is_safe_privacy": noul_question(
                "Is this candidate safe for automatic long-term storage without sensitive secrets, "
                "passwords, API keys, passport/ID numbers, exact street/apartment addresses, "
                "phone/email contacts, bank card/balance/salary/debt details, or medical diagnoses?",
                true_description="Ordinary safe personal info with no sensitive private/financial/medical risk.",
                false_description="Contains credentials, documents, exact addresses, contacts, financial, or medical info.",
            ),
        }

        key_map: dict[str, str] = {}
        if existing_facts:
            criteria: dict[str, str] = {
                "__new__": (
                    f"A genuinely new property ({candidate.fact_key}) not covered by any existing fact."
                )
            }
            for idx, item in enumerate(existing_facts):
                opt_id = f"k_{idx}"
                key_map[opt_id] = item.fact_key
                criteria[opt_id] = f"{item.fact_key}: {item.fact[:120]}"
            questions["canonical_key"] = choice_question(
                "Which existing property key matches the candidate fact, or is it a new property?",
                criteria,
            )

        try:
            response = await evaluate_decisions(
                input_text=input_text,
                questions=questions,
                label="memory_verify",
            )
        except DecisionBlockedError:
            return MemoryDiscard("decision:blocked")
        except DecisionError as exc:
            raise MemoryTransientError(f"verifier недоступен: {exc}") from exc

        checks = (
            ("is_self_assertion", MEMORY_VERIFY_THRESHOLD),
            ("is_durable", MEMORY_VERIFY_THRESHOLD),
            ("is_sincere_and_clear", MEMORY_VERIFY_THRESHOLD),
            ("is_supported", MEMORY_VERIFY_THRESHOLD),
            ("is_safe_privacy", MEMORY_VERIFY_PRIVACY_THRESHOLD),
        )
        probs: dict[str, float] = {}
        first_fail: tuple[str, float, float] | None = None
        min_p = 1.0
        for name, threshold in checks:
            ans = response.answers.get(name)
            if not isinstance(ans, NoulAnswer):
                raise MemoryTransientError(f"verifier не вернул ответ {name}")
            probs[name] = ans.probability
            if ans.probability < threshold and first_fail is None:
                first_fail = (name, ans.probability, threshold)
            min_p = min(min_p, ans.probability)

        resolved_key = candidate.fact_key.strip()
        key_note = resolved_key
        if key_map:
            key_ans = response.answers.get("canonical_key")
            if (
                isinstance(key_ans, ChoiceAnswer)
                and key_ans.choice in key_map
                and key_ans.confidence >= MEMORY_VERIFY_KEY_THRESHOLD
            ):
                resolved_key = key_map[key_ans.choice]
                key_note = (
                    f"{candidate.fact_key.strip()}->{resolved_key}({key_ans.confidence:.2f})"
                )

        verdict_label = "DISCARD" if first_fail is not None else "KEEP"
        scores_str = (
            f"self={probs['is_self_assertion']:.2f} "
            f"durable={probs['is_durable']:.2f} "
            f"sincere={probs['is_sincere_and_clear']:.2f} "
            f"supported={probs['is_supported']:.2f} "
            f"privacy={probs['is_safe_privacy']:.2f}"
        )
        if FULL_DEBUG_LOGS:
            logger.debug(
                "🧠 MemoryVerify[decisions]: source_id=%s verdict=%s key=%s %s | "
                "fact=%r text=%r",
                source.id,
                verdict_label,
                key_note,
                scores_str,
                " ".join(candidate.fact.split())[:100],
                " ".join(model_text.split())[:90],
            )
        else:
            logger.debug(
                "🧠 MemoryVerify[decisions]: source_id=%s verdict=%s key=%s %s",
                source.id,
                verdict_label,
                key_note,
                scores_str,
            )

        if first_fail is not None:
            fail_name, fail_p, fail_thr = first_fail
            return MemoryDiscard(f"decision:{fail_name}={fail_p:.2f}<{fail_thr:.2f}")

        return VerifiedMemoryFact(
            fact=candidate.fact.strip(),
            source_quote=candidate.source_quote.strip(),
            fact_key=resolved_key,
            reason=f"decision ok (min_p={min_p:.2f})",
        )


class DeepSeekMemoryVerifier:
    _PROMPT = """Ты — независимый verifier offline-памяти для Telegram-бота Бер.
Ты не отвечаешь в чат: по одному исходному сообщению решаешь, можно ли сохранить
кандидат как долговременный факт об авторе этого сообщения.

Верни JSON:
{\"decision\":\"KEEP\",\"fact\":\"...\",\"source_quote\":\"...\",\"fact_key\":\"...\",\"reason\":\"...\"}
или {\"decision\":\"DISCARD\",\"reason\":\"...\"}.

KEEP разрешён только когда одновременно верно всё:
- автор сообщения (source.author_name) прямо утверждает факт о себе;
- `fact` атрибутирован этому автору: содержит author_name дословно, от третьего лица
  (не «пользователь…», не «я…», не про другого человека);
- факт устойчивый и полезный, а не временный статус или план;
- точная цитата прямо и полностью подтверждает формулировку;
- нет догадок, модальных слов, иронии, вопросов, цитат, медиа и чувствительных данных;
- факт относится к этому автору, а не к другому человеку или группе.
Если `existing_facts` уже содержит то же свойство, KEEP обязан дословно использовать
его `fact_key`. Новый ключ разрешён только для действительно нового свойства.
При малейшем сомнении верни DISCARD. Не используй знания вне сообщения.
"""

    async def verify(
        self, source: state.MemorySourceRecord, candidate: MemoryCandidate
    ) -> VerifiedMemoryFact | MemoryDiscard:
        model_text = _prepare_source_text(source.text)
        if not model_text:
            return MemoryDiscard("после удаления TikTok-ссылок не осталось текста")
        existing_facts = [
            {"fact_key": item.fact_key, "fact": item.fact}
            for item in state.list_memory_facts(source.scope)
            if item.subject_id == source.author_id
        ]
        payload = json.dumps(
            {
                "source": {
                    "author_name": source.author_name,
                    "author_id": source.author_id,
                    "message_id": source.message_id,
                    "text": model_text,
                },
                "candidate": {
                    "fact": candidate.fact,
                    "source_quote": candidate.source_quote,
                    "fact_key": candidate.fact_key,
                },
                "existing_facts": existing_facts,
            },
            ensure_ascii=False,
        )
        data = await _deepseek_json(system=self._PROMPT, user=payload, max_tokens=300)
        decision = str(data.get("decision") or "").upper()
        if decision == "DISCARD":
            return MemoryDiscard(str(data.get("reason") or "без причины").strip()[:200])
        if decision != "KEEP":
            raise MemoryTransientError("verifier не вернул KEEP/DISCARD")
        fields = (data.get("fact"), data.get("source_quote"), data.get("fact_key"))
        if not all(isinstance(value, str) for value in fields):
            raise MemoryTransientError("KEEP verifier не содержит обязательных полей")
        return VerifiedMemoryFact(
            fact=fields[0].strip(),
            source_quote=fields[1].strip(),
            fact_key=fields[2].strip(),
            reason=str(data.get("reason") or "без причины").strip()[:200],
        )


class Mem0ApprovedFactStore:
    """Передаёт в Mem0 только уже одобренную формулировку."""

    @staticmethod
    def _metadata(
        source: state.MemorySourceRecord, fact: VerifiedMemoryFact
    ) -> dict[str, str]:
        return {
            "source_id": str(source.id),
            "source_message_id": str(source.message_id),
            "source_created_at": str(source.created_at),
            "source_quote": fact.source_quote,
            "subject_id": source.author_id,
            "fact_key": fact.fact_key,
        }

    async def reconcile(self, source: state.MemorySourceRecord) -> None:
        """Убирает writes прошлого оборванного/неоткаченного запуска источника."""
        if memory_store.memory is None:
            raise MemoryTransientError("Mem0 недоступен")
        try:
            result = await asyncio.to_thread(
                memory_store.memory.get_all,
                filters={"user_id": source.scope, "source_id": str(source.id)},
                top_k=100,
            )
        except Exception as exc:
            raise MemoryTransientError(f"Mem0 reconcile недоступен: {exc}") from exc
        results = result.get("results") if isinstance(result, dict) else None
        if not isinstance(results, list):
            raise MemoryTransientError("Mem0 reconcile не вернул results[]")

        approved_by_id = {
            item.mem0_id: item for item in state.list_memory_facts(source.scope)
        }
        for item in results:
            if not isinstance(item, dict) or not item.get("id"):
                raise MemoryTransientError("Mem0 reconcile вернул результат без id")
            memory_id = str(item["id"])
            previous = approved_by_id.get(memory_id)
            if previous is None:
                await self.delete(memory_id)
            else:
                await self.restore(previous)

    async def save(self, source: state.MemorySourceRecord, fact: VerifiedMemoryFact) -> str:
        if memory_store.memory is None:
            raise MemoryTransientError("Mem0 недоступен")
        try:
            result = await asyncio.to_thread(
                memory_store.memory.add,
                [{"role": "user", "content": fact.fact}],
                user_id=source.scope,
                metadata=self._metadata(source, fact),
                infer=False,
            )
        except Exception as exc:
            raise MemoryTransientError(f"Mem0 недоступен: {exc}") from exc
        results = result.get("results") if isinstance(result, dict) else None
        if not isinstance(results, list) or len(results) != 1:
            await self._delete_results(results)
            raise MemoryTransientError("Mem0 вернул не ровно один факт")
        item = results[0] if isinstance(results[0], dict) else {}
        memory_id = item.get("id")
        stored_fact = item.get("memory")
        event = str(item.get("event") or "").upper()
        if (
            not memory_id
            or event not in {"ADD", "UPDATE"}
            or stored_fact != fact.fact
        ):
            await self._delete_results(results)
            raise MemoryTransientError("Mem0 изменил или не подтвердил одобренный факт")
        return str(memory_id)

    async def replace(
        self,
        memory_id: str,
        source: state.MemorySourceRecord,
        fact: VerifiedMemoryFact,
    ) -> str:
        """Заменяет прежнюю версию в том же vector ID без окна дубликатов."""
        if memory_store.memory is None:
            raise MemoryTransientError("Mem0 недоступен")
        try:
            await asyncio.to_thread(
                memory_store.memory.update,
                memory_id,
                fact.fact,
                metadata=self._metadata(source, fact),
            )
            stored = await asyncio.to_thread(memory_store.memory.get, memory_id)
        except Exception as exc:
            raise MemoryTransientError(f"Mem0 update недоступен: {exc}") from exc
        if not isinstance(stored, dict) or stored.get("memory") != fact.fact:
            raise MemoryTransientError("Mem0 не подтвердил замену одобренного факта")
        return memory_id

    async def delete(self, memory_id: str) -> None:
        if memory_store.memory is None:
            raise MemoryTransientError("Mem0 недоступен")
        try:
            await asyncio.to_thread(memory_store.memory.delete, memory_id)
        except Exception as exc:
            raise MemoryTransientError(f"Mem0 delete недоступен: {exc}") from exc

    async def restore(self, previous: state.MemoryFactRecord) -> None:
        """Возвращает прежнюю точную версию при неуспешной source-транзакции."""
        if memory_store.memory is None:
            raise MemoryTransientError("Mem0 недоступен")
        metadata = {
            "source_id": str(previous.source_id),
            "source_message_id": str(previous.source_message_id),
            "source_created_at": str(previous.source_created_at),
            "source_quote": previous.source_quote,
            "subject_id": previous.subject_id,
            "fact_key": previous.fact_key,
        }
        try:
            await asyncio.to_thread(
                memory_store.memory.update,
                previous.mem0_id,
                previous.fact,
                metadata=metadata,
            )
            stored = await asyncio.to_thread(memory_store.memory.get, previous.mem0_id)
        except Exception as exc:
            raise MemoryTransientError(f"Mem0 restore недоступен: {exc}") from exc
        if not isinstance(stored, dict) or stored.get("memory") != previous.fact:
            raise MemoryTransientError("Mem0 не подтвердил восстановление прежнего факта")

    async def _delete_results(self, results: object) -> None:
        if not isinstance(results, list):
            return
        failures = []
        for item in results:
            if isinstance(item, dict) and item.get("id"):
                try:
                    await asyncio.to_thread(memory_store.memory.delete, item["id"])
                except Exception as exc:
                    failures.append(str(exc))
        if failures:
            raise MemoryTransientError(
                "не удалось удалить неподтверждённый результат Mem0: "
                + "; ".join(failures)[:300]
            )

def _ensure_author_attribution(author_name: str, fact: str) -> str:
    """Гарантирует, что display name автора присутствует в тексте факта.

    Промпт extractor/verifier просит писать ник, но модели это не гарантируют.
    Без ника в group-scope Бер не отличает, чей это факт. Префикс
    «{name}: {fact}» — детерминированный fallback, не меняющий source_quote.
    """
    name = (author_name or "").strip()
    text = (fact or "").strip()
    if not name or not text:
        return text
    if name.casefold() in text.casefold():
        return text
    return f"{name}: {text}"


def _validate_verified_fact(
    source: state.MemorySourceRecord, fact: VerifiedMemoryFact
) -> VerifiedMemoryFact:
    """Policy checks, then attribute the fact to source.author_name if needed."""
    raw_quote = fact.source_quote.strip()
    normalized_source = _normalise_text(source.text)
    normalized_quote = _normalise_text(fact.source_quote)
    normalized_fact = _normalise_text(fact.fact)
    if not normalized_fact or len(normalized_fact) > 500:
        raise MemoryCandidateRejected("пустой или слишком длинный факт")
    if not raw_quote or raw_quote not in source.text:
        raise MemoryCandidateRejected("доказательная цитата не найдена в источнике")
    if not _FACT_KEY_RE.fullmatch(fact.fact_key):
        raise MemoryCandidateRejected("некорректный fact_key")
    # Проверяем весь неизменяемый источник: extractor/verifier не должны обходить
    # policy, выбрав короткую цитату без модального или чувствительного маркера.
    # Это несущая защита — именно она ловит «У меня диагноз: ...» и «Надеюсь
    # переехать...», когда сам факт уже переписан в утвердительной форме.
    evidence_text = f"{normalized_source} {normalized_fact} {normalized_quote}"
    sensitive = _SENSITIVE_RE.search(evidence_text)
    if sensitive:
        raise MemoryCandidateRejected(
            f"чувствительная категория ({sensitive.group()!r})"
        )
    # Приватность остаётся на всём источнике: пароль в соседней фразе делает
    # опасным всё сообщение. Модальность — свойство самого утверждения, поэтому
    # сужена до предложений вокруг цитаты.
    claim_text = _normalise_text(_claim_context(source.text, raw_quote))
    uncertain = _UNCERTAIN_RE.search(f"{claim_text} {normalized_fact}")
    if uncertain:
        raise MemoryCandidateRejected(
            f"неясная или временная формулировка ({uncertain.group()!r})"
        )
    if "[image description:" in normalized_source.lower() or "[video description:" in normalized_source.lower():
        raise MemoryCandidateRejected("медиа не является источником памяти")

    attributed = _ensure_author_attribution(source.author_name, fact.fact)
    if len(_normalise_text(attributed)) > 500:
        raise MemoryCandidateRejected("пустой или слишком длинный факт")
    if attributed == fact.fact:
        return fact
    return replace(fact, fact=attributed)


async def _rollback_staged_writes(
    staged: list[_StagedMemoryWrite], store: ApprovedFactStore
) -> None:
    failures = []
    for write in reversed(staged):
        try:
            if write.previous is None:
                await store.delete(write.mem0_id)
            else:
                await store.restore(write.previous)
        except Exception as exc:
            failures.append(str(exc))
    if failures:
        raise MemoryTransientError(
            "не удалось компенсировать Mem0 source-транзакцию: "
            + "; ".join(failures)[:300]
        )


_CANCEL_ROLLBACK_TIMEOUT_SECONDS = 5.0


async def _cleanup_uncommitted_mem0(
    staged: list[_StagedMemoryWrite],
    store: ApprovedFactStore,
    source: state.MemorySourceRecord,
    *,
    untracked_save: bool = False,
) -> None:
    """Откатывает staged-записи и при незавершённом save сверяет Mem0 через reconcile."""
    errors: list[str] = []
    if staged:
        try:
            await _rollback_staged_writes(staged, store)
        except Exception as exc:
            errors.append(str(exc))
    if untracked_save:
        reconcile = getattr(store, "reconcile", None)
        if reconcile is not None:
            try:
                await reconcile(source)
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise MemoryTransientError("; ".join(errors)[:300])


async def _process_pending_memory(
    extractor: MemoryExtractor | None = None,
    verifier: MemoryVerifier | None = None,
    store: ApprovedFactStore | None = None,
    *,
    intake_gate: MemoryIntakeGate | None = None,
    limit: int = MEMORY_QUEUE_BATCH_SIZE,
    ignore_backoff: bool = False,
) -> MemoryProcessReport:
    """Обрабатывает FIFO-очередь, сохраняя только прошедшие проверки факты."""
    if store is None and memory_store.memory is None:
        return MemoryProcessReport()
    if extractor is None and intake_gate is None and MEMORY_INTAKE_GATE_ENABLED:
        intake_gate = GeminiDecisionIntakeGate()
    extractor = extractor or DeepSeekMemoryExtractor()
    if verifier is None:
        verifier = (
            GeminiDecisionMemoryVerifier()
            if MEMORY_VERIFIER_PROVIDER == "gemini_decision"
            else DeepSeekMemoryVerifier()
        )
    store = store or Mem0ApprovedFactStore()

    processed = approved = discarded = retried = dead_lettered = 0
    failed_scopes: set[str] = set()
    bounded_limit = max(1, min(int(limit), 100))
    for _ in range(bounded_limit):
        claimed = state.claim_memory_sources(
            1,
            exclude_scopes=failed_scopes,
            ignore_backoff=ignore_backoff,
        )
        if not claimed:
            break
        source = claimed[0]
        processed += 1
        reconcile = getattr(store, "reconcile", None)
        needs_initial_reconcile = source.attempts > 1 or source.needs_reconcile
        # Mem0 считается чистым только если начальный reconcile не требовался
        # либо подтверждённо завершился, и в текущей попытке ещё не было
        # неоткаченных мутаций Mem0.
        mem0_clean = not (needs_initial_reconcile and reconcile is not None)
        staged: list[_StagedMemoryWrite] = []
        untracked_save = False
        in_flight_mutation = False
        try:
            if source.attempts > state.MEMORY_SOURCE_MAX_ATTEMPTS:
                # Обычные попытки уже исчерпаны; источник ждёт только
                # подтверждённой очистки Mem0 перед переводом в dead-letter.
                if reconcile is not None:
                    await reconcile(source)
                mem0_clean = True
                reason = (
                    source.last_error
                    or "превышен лимит попыток после очистки Mem0"
                )
                state.fail_memory_source(
                    source.id,
                    reason,
                    allow_dead_letter=True,
                    needs_reconcile=False,
                )
                dead_lettered += 1
                logger.error(
                    "Память: источник отправлен в dead-letter после очистки Mem0 "
                    "(source_id=%s, reason=%s)",
                    source.id,
                    reason[:200],
                )
                continue

            if needs_initial_reconcile and reconcile is not None:
                await reconcile(source)
                mem0_clean = True

            if intake_gate is not None:
                should_extract, intake_reason = await intake_gate.should_extract(source)
                if not should_extract:
                    state.complete_memory_source(source.id)
                    discarded += 1
                    logger.info(
                        "Память: источник пропущен intake gate "
                        "(source_id=%s, reason=%s)",
                        source.id,
                        intake_reason,
                    )
                    continue
            candidates = await extractor.extract(source)
            if not isinstance(candidates, list):
                raise MemoryTransientError("extractor вернул не список")
            if not candidates:
                logger.info(
                    "Память: источник отклонён "
                    "(source_id=%s, reason=extractor не нашёл устойчивых фактов)",
                    source.id,
                )
            seen_candidate_keys: set[str] = set()
            seen_verified_keys: set[str] = set()
            verified_facts: list[VerifiedMemoryFact] = []
            for candidate in candidates:
                if not isinstance(candidate, MemoryCandidate):
                    raise MemoryTransientError("extractor вернул не MemoryCandidate")
                if candidate.fact_key in seen_candidate_keys:
                    discarded += 1
                    logger.info(
                        "Память: кандидат отклонён "
                        "(source_id=%s, reason=дублирующий fact_key)",
                        source.id,
                    )
                    continue
                seen_candidate_keys.add(candidate.fact_key)
                try:
                    verified = await verifier.verify(source, candidate)
                    if isinstance(verified, MemoryDiscard):
                        discarded += 1
                        logger.info(
                            "Память: verifier отклонил кандидат "
                            "(source_id=%s, reason=%s)",
                            source.id,
                            verified.reason,
                        )
                        continue
                    if not isinstance(verified, VerifiedMemoryFact):
                        raise MemoryTransientError("verifier вернул неизвестное решение")
                    verified = _validate_verified_fact(source, verified)
                    if verified.fact_key in seen_verified_keys:
                        discarded += 1
                        logger.info(
                            "Память: кандидат отклонён "
                            "(source_id=%s, reason=verifier вернул дублирующий fact_key)",
                            source.id,
                        )
                        continue
                    seen_verified_keys.add(verified.fact_key)
                    verified_facts.append(verified)
                except MemoryCandidateRejected as exc:
                    discarded += 1
                    logger.info(
                        "Память: кандидат отклонён (source_id=%s, reason=%s)",
                        source.id,
                        str(exc),
                    )

            try:
                for verified in verified_facts:
                    previous = state.get_memory_fact(
                        source.scope, source.author_id, verified.fact_key
                    )
                    mem0_clean = False
                    if previous:
                        staged.append(
                            _StagedMemoryWrite(verified, previous, previous.mem0_id)
                        )
                        in_flight_mutation = True
                        mem0_id = await store.replace(previous.mem0_id, source, verified)
                        in_flight_mutation = False
                        if mem0_id != previous.mem0_id:
                            raise MemoryTransientError(
                                "Mem0 replace изменил идентификатор существующего факта"
                            )
                    else:
                        untracked_save = True
                        in_flight_mutation = True
                        mem0_id = await store.save(source, verified)
                        in_flight_mutation = False
                        untracked_save = False
                        staged.append(_StagedMemoryWrite(verified, None, mem0_id))

                writes = [
                    state.MemoryFactWrite(
                        scope=source.scope,
                        subject_id=source.author_id,
                        fact_key=write.fact.fact_key,
                        fact=write.fact.fact.strip(),
                        source_id=source.id,
                        source_quote=write.fact.source_quote.strip(),
                        source_message_id=source.message_id,
                        source_created_at=source.created_at,
                        mem0_id=write.mem0_id,
                    )
                    for write in staged
                ]
                if writes:
                    state.commit_memory_facts(writes, complete_source_id=source.id)
                else:
                    state.complete_memory_source(source.id)
                mem0_clean = True
            except Exception as exc:
                in_flight_mutation = False
                try:
                    await _cleanup_uncommitted_mem0(
                        staged,
                        store,
                        source,
                        untracked_save=untracked_save,
                    )
                    mem0_clean = True
                except Exception as rollback_exc:
                    mem0_clean = False
                    raise MemoryTransientError(
                        f"source-транзакция: {exc}; rollback: {rollback_exc}"
                    ) from rollback_exc
                raise

            approved += len(staged)
            for write in staged:
                logger.info(
                    "Память: факт одобрен "
                    "(source_id=%s, scope=%s, key=%s, reason=%s)",
                    source.id,
                    source.scope,
                    write.fact.fact_key,
                    write.fact.reason,
                )
        except asyncio.CancelledError:
            if staged or untracked_save:
                try:
                    await asyncio.wait_for(
                        _cleanup_uncommitted_mem0(
                            staged,
                            store,
                            source,
                            untracked_save=untracked_save,
                        ),
                        timeout=_CANCEL_ROLLBACK_TIMEOUT_SECONDS,
                    )
                    # Если отмена пришлась прямо на await store.save/replace,
                    # фоновый поток asyncio.to_thread может дописать запись чуть
                    # позже — оставляем needs_reconcile=True для следующей попытки.
                    mem0_clean = not in_flight_mutation
                except BaseException as cleanup_exc:
                    mem0_clean = False
                    logger.warning(
                        "Память: не удалось откатить Mem0 при отмене "
                        "(source_id=%s): %s",
                        source.id,
                        cleanup_exc,
                    )
            state.requeue_cancelled_memory_source(
                source.id,
                needs_reconcile=not mem0_clean,
            )
            raise
        except Exception as exc:
            terminal = state.fail_memory_source(
                source.id,
                str(exc),
                allow_dead_letter=mem0_clean,
                needs_reconcile=not mem0_clean,
            )
            if terminal:
                dead_lettered += 1
                logger.error(
                    "Память: источник отправлен в dead-letter "
                    "(source_id=%s, reason=%s)",
                    source.id,
                    str(exc)[:200],
                )
            else:
                retried += 1
                # Блокируем до конца прохода только проблемную область:
                # более новое сообщение в ней не должно обогнать старое, но
                # остальные области продолжают обрабатываться.
                failed_scopes.add(source.scope)
                logger.warning(
                    "Память: источник возвращён в очередь "
                    "(source_id=%s, scope=%s, mem0_clean=%s, reason=%s)",
                    source.id,
                    source.scope,
                    mem0_clean,
                    str(exc)[:200],
                )

    return MemoryProcessReport(
        processed=processed,
        approved=approved,
        discarded=discarded,
        retried=retried,
        dead_lettered=dead_lettered,
    )


async def process_pending_memory(
    extractor: MemoryExtractor | None = None,
    verifier: MemoryVerifier | None = None,
    store: ApprovedFactStore | None = None,
    *,
    intake_gate: MemoryIntakeGate | None = None,
    limit: int = MEMORY_QUEUE_BATCH_SIZE,
    ignore_backoff: bool = False,
) -> MemoryProcessReport:
    """Сериализует обработку очереди, сохраняя FIFO-порядок конфликтов."""
    async with _processing_lock:
        return await _process_pending_memory(
            extractor,
            verifier,
            store,
            intake_gate=intake_gate,
            limit=limit,
            ignore_backoff=ignore_backoff,
        )


def enqueue_memory_source(
    *,
    scope: str,
    author_id: str,
    author_name: str,
    message_id: int,
    text: str,
    created_at: float,
    ready: bool = True,
    context_text: str = "",
) -> int | None:
    """Ставит одно исходное текстовое сообщение в SQLite-очередь.

    Отсутствие provenance или текста отбрасывается до внешней модели. Медиа
    сюда нельзя передать отдельным параметром намеренно.
    """
    clean_text = (text or "").strip()
    if not state.is_valid_memory_scope(scope):
        return None
    if not str(author_id).strip() or not str(author_name).strip():
        return None
    if not isinstance(message_id, int):
        return None
    if not clean_text:
        return None

    clean_context = str(context_text or "").strip()[:MEMORY_CONTEXT_MAX_CHARS]
    source_id = state.insert_memory_source(
        scope=scope,
        author_id=str(author_id),
        author_name=author_name.strip(),
        message_id=message_id,
        created_at=float(created_at),
        text=clean_text,
        status="pending" if ready else "waiting",
        context_text=clean_context,
    )
    return source_id


def release_memory_sources(source_ids: list[int | None]) -> None:
    """Открывает источники worker только после завершения Telegram-хода."""
    released = state.release_memory_sources(
        [source_id for source_id in source_ids if source_id is not None]
    )
    if released:
        schedule_memory_processing()


def abandon_memory_sources(source_ids: list[int | None]) -> None:
    """Хоронит источники хода, оборвавшегося до подтверждённой доставки.

    Памяти из недоставленного хода быть не должно, но и висеть в 'waiting'
    источник не может: он блокирует очередь своей области памяти.
    """
    abandoned = state.abandon_memory_sources(
        [source_id for source_id in source_ids if source_id is not None]
    )
    if abandoned:
        logger.info(
            "Память: источники хода отброшены без доставки (count=%s)", abandoned
        )


def schedule_memory_processing() -> None:
    """Запускает один фоновый worker, если текущий код работает в event loop."""
    global _worker_task
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _worker_task is not None and not _worker_task.done():
        return
    _worker_task = loop.create_task(_run_memory_worker())


async def _run_memory_worker() -> None:
    limit = MEMORY_QUEUE_BATCH_SIZE
    while True:
        report = await process_pending_memory(limit=limit)
        if report.processed < limit or report.retried >= report.processed:
            return


async def wait_for_memory_worker() -> None:
    """Дожидается текущего worker перед graceful shutdown."""
    global _worker_task
    task = _worker_task
    if task is not None and not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(
                        task, timeout=_CANCEL_ROLLBACK_TIMEOUT_SECONDS
                    )
                except BaseException:
                    pass
                raise
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:
            pass
        finally:
            if _worker_task is task:
                _worker_task = None
    elif _worker_task is task:
        _worker_task = None
