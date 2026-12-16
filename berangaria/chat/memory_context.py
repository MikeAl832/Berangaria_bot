"""Build and validate long-term-memory context for chat requests."""

import logging
import math
import re
from collections.abc import Callable

from berangaria.chat.history_rendering import (
    is_chat_event_entry,
    is_summary_entry,
)
from berangaria.config import FULL_DEBUG_LOGS
from berangaria.core import state
from berangaria.core.decisions import NoulAnswer, evaluate_decisions, noul_question
from berangaria.core.utils import is_low_signal_user_text

logger = logging.getLogger(__name__)

_MEMORY_TERM_RE = re.compile(r"[^\W_]{4,}", flags=re.UNICODE)
_MEMORY_RECALL_RE = re.compile(
    r"\b(?:что|чего)\s+ты(?:\s+(?:вообще|там|тут|уже))?\s+"
    r"(?:(?:обо?\s+мне|про\s+меня)\s+(?:помни\w*|знае\w*)|"
    r"(?:помни\w*|знае\w*)\s+(?:обо?\s+мне|про\s+меня))|"
    r"\b(?:расскажи|напомни)\w*(?:\s+мне)?\s+"
    r"(?:что\s+ты\s+(?:помни\w*|знае\w*)\s+)?(?:обо?\s+мне|про\s+меня)",
    flags=re.IGNORECASE,
)
_MEMORY_STOP_WORDS = {
    "какой",
    "какая",
    "какие",
    "который",
    "которая",
    "которые",
    "меня",
    "мне",
    "тебя",
    "тебе",
    "твой",
    "твоя",
    "свой",
    "своя",
    "пользователь",
    "использует",
    "сейчас",
    "сегодня",
    "просто",
    "скажи",
    "назови",
    "пожалуйста",
    "about",
    "what",
    "which",
    "user",
}


def is_meaningful_query(text: str, *, min_chars: int) -> bool:
    """Reject short, service-only, and URL-only retrieval queries."""
    return not is_low_signal_user_text(text, min_alnum=min_chars)


def build_search_query(
    history: list,
    user_name: str,
    *,
    min_chars: int,
    recent_messages: int,
    extract_plain_text: Callable[[object], str],
) -> str:
    """Build retrieval text from the most recent meaningful user messages."""
    candidates: list[str] = []
    for entry in reversed(history or []):
        if (
            entry.get("role") != "user"
            or is_summary_entry(entry)
            or is_chat_event_entry(entry)
        ):
            continue
        plain = extract_plain_text(entry.get("content", ""))
        if not is_meaningful_query(plain, min_chars=min_chars):
            continue
        candidates.append(plain)
        if len(candidates) >= recent_messages:
            break
    if candidates:
        return "\n".join(reversed(candidates))[:1000]
    return (
        user_name
        if is_meaningful_query(user_name, min_chars=min_chars)
        else ""
    )


def build_relevance_query(
    history: list,
    user_name: str,
    *,
    min_chars: int,
    extract_plain_text: Callable[[object], str],
) -> str:
    """Return only the latest meaningful topic for fail-closed filtering."""
    for entry in reversed(history or []):
        if (
            entry.get("role") != "user"
            or is_summary_entry(entry)
            or is_chat_event_entry(entry)
        ):
            continue
        plain = extract_plain_text(entry.get("content", ""))
        if is_meaningful_query(plain, min_chars=min_chars):
            return plain[:1000]
    return (
        user_name
        if is_meaningful_query(user_name, min_chars=min_chars)
        else ""
    )


def _memory_terms(text: str) -> set[str]:
    return {
        token
        for token in _MEMORY_TERM_RE.findall((text or "").casefold())
        if token not in _MEMORY_STOP_WORDS
    }


def is_general_recall(query: str) -> bool:
    return bool(_MEMORY_RECALL_RE.search(query or ""))


def _fact_matches_query(fact: str, query: str) -> bool:
    if not query or is_general_recall(query):
        return True
    fact_terms = _memory_terms(fact)
    query_terms = _memory_terms(query)
    return any(
        fact_term == query_term
        or (
            len(fact_term) >= 5
            and len(query_term) >= 5
            and fact_term[:5] == query_term[:5]
        )
        for fact_term in fact_terms
        for query_term in query_terms
    )


def approved_recall_results(scope: str, *, search_limit: int) -> dict:
    """Return only facts from the approved SQLite registry."""
    facts = state.list_memory_facts(scope)[-search_limit:]
    return {
        "results": [
            {"id": fact.mem0_id, "memory": fact.fact, "score": 1.0}
            for fact in facts
        ]
    }


def _item_score(item: dict) -> float:
    """Extract a finite numeric relevance score, treating None/missing as 0.0."""
    raw = item.get("score")
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def format_memory_block(
    mem_results: dict,
    query: str = "",
    *,
    min_score: float,
    max_chars: int,
    search_limit: int,
) -> str:
    """Format relevant memory facts under the configured size budget."""
    results = (mem_results or {}).get("results") or []
    if not results:
        return ""
    results = sorted(results, key=_item_score, reverse=True)
    lines = []
    total = 0
    for item in results:
        if _item_score(item) < min_score:
            continue
        fact = (item.get("memory") or "").strip()
        if not fact or not _fact_matches_query(fact, query):
            continue
        line = f"- {fact}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line)
        if len(lines) >= search_limit:
            break
    return "\n".join(lines)


def count_memory_block_facts(mem_text: str) -> int:
    """Count facts that survived formatting."""
    return sum(1 for line in mem_text.splitlines() if line.startswith("- "))


def filter_approved_results(mem_results: dict, scope: str) -> dict:
    """Fail closed by checking scope, ID, and exact text against SQLite."""
    approved = {
        fact.mem0_id: fact.fact for fact in state.list_memory_facts(scope)
    }
    raw_results = (mem_results or {}).get("results") or []
    results = []
    seen_ids: set[str] = set()
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        memory_id = str(item.get("id") or "")
        memory_text = item.get("memory")
        if (
            not memory_id
            or memory_id in seen_ids
            or approved.get(memory_id) != memory_text
        ):
            continue
        seen_ids.add(memory_id)
        results.append(item)
    return {"results": results}


def build_dialogue_snippet(
    history: list,
    *,
    max_messages: int = 4,
    max_chars: int = 1200,
    extract_plain_text: Callable[[object], str],
) -> str:
    """Build a compact recent-dialogue snippet for semantic memory relevance."""
    picked: list[str] = []
    for entry in reversed(history or []):
        role = entry.get("role")
        if role not in {"user", "assistant"}:
            continue
        if is_summary_entry(entry) or is_chat_event_entry(entry):
            continue
        if role == "user":
            plain = extract_plain_text(entry.get("content", ""))
            speaker = entry.get("author_name") or "Собеседник"
        else:
            plain = str(entry.get("content") or "").strip()
            speaker = "Бер"
        clean = " ".join(plain.split())
        if not clean or clean in {
            "(без текста)",
            "(сообщение без текста)",
            "без текста",
            "сообщение без текста",
        }:
            continue
        if clean.startswith(("[Image description:", "[Video description:", "[Audio description:")):
            continue
        picked.append(f"{speaker}: {clean[:280]}")
        if len(picked) >= max_messages:
            break
    if not picked:
        return ""
    snippet = "\n".join(reversed(picked))
    if len(snippet) > max_chars:
        snippet = snippet[-max_chars:]
    return snippet.strip()


def format_ranked_facts(
    facts: list[tuple[str, float]],
    *,
    max_chars: int,
    search_limit: int,
) -> str:
    """Format ranked `(fact, score)` pairs within the memory block budget."""
    deduped: dict[str, float] = {}
    for raw_fact, score in facts:
        clean = (raw_fact or "").strip()
        if not clean:
            continue
        if clean not in deduped or score > deduped[clean]:
            deduped[clean] = score
    ordered = sorted(deduped.items(), key=lambda item: item[1], reverse=True)
    lines: list[str] = []
    total = 0
    for fact, _score in ordered:
        line = f"- {fact}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line)
        if len(lines) >= search_limit:
            break
    return "\n".join(lines)


async def rerank_facts_with_decisions(
    *,
    dialogue_snippet: str,
    user_name: str,
    facts: list[str],
    threshold: float,
    max_chars: int,
    search_limit: int,
    timeout: float,
) -> str:
    """Score candidate facts against recent dialogue via Gemini Decisions."""
    unique_facts: list[str] = []
    seen: set[str] = set()
    for raw_fact in facts:
        clean = (raw_fact or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            unique_facts.append(clean)
        if len(unique_facts) >= 30:
            break

    if not unique_facts or not (dialogue_snippet or "").strip():
        return ""

    input_text = (
        f"Текущий собеседник: {user_name}\n\n"
        f"Последние реплики диалога (нижняя — самая свежая):\n{dialogue_snippet}"
    )
    questions = {
        f"f_{idx}": noul_question(
            "Is recalling this stored fact genuinely relevant and useful for responding "
            f"naturally to the latest message in the dialogue?\nFact: {fact}",
            true_description=(
                "Topically connected to the latest message or directly helpful for the reply."
            ),
            false_description=(
                "Unrelated to the current topic, random background noise, or forced."
            ),
        )
        for idx, fact in enumerate(unique_facts)
    }

    response = await evaluate_decisions(
        input_text=input_text,
        questions=questions,
        timeout=timeout,
        label="memory_retrieval",
    )
    scored: list[tuple[str, float]] = []
    audit_entries: list[str] = []
    for idx, fact in enumerate(unique_facts):
        answer = response.answers.get(f"f_{idx}")
        prob = answer.probability if isinstance(answer, NoulAnswer) else 0.0
        kept = isinstance(answer, NoulAnswer) and prob >= threshold
        if kept:
            scored.append((fact, prob))
        if FULL_DEBUG_LOGS:
            tag = "KEEP" if kept else "SKIP"
            audit_entries.append(f"[{tag} {prob:.2f}] {fact[:80]}")

    if FULL_DEBUG_LOGS:
        last_line = next(
            (line.strip() for line in reversed(dialogue_snippet.splitlines()) if line.strip()),
            "",
        )
        logger.debug(
            "🧠 MemoryRetrieval[decisions]: thr=%.2f kept=%d/%d user=%s query=%r | %s",
            threshold,
            len(scored),
            len(unique_facts),
            user_name,
            last_line[:90],
            "; ".join(audit_entries),
        )
    else:
        logger.debug(
            "🧠 MemoryRetrieval[decisions]: thr=%.2f kept=%d/%d",
            threshold,
            len(scored),
            len(unique_facts),
        )

    return format_ranked_facts(
        scored,
        max_chars=max_chars,
        search_limit=search_limit,
    )
