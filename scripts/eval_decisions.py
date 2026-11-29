"""Live simulation suite for Gemini Decision 1 memory & ambient pipelines.

Runs against the real Gemini Decisions API (and DeepSeek extractor for e2e)
using an isolated temporary SQLite database and an in-memory stub fact store.
Production `bot_state.db`, `bot.log`, and Qdrant/Mem0 are never touched.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


@dataclass
class CaseResult:
    suite: str
    name: str
    passed: bool
    latency_ms: float
    detail: str


async def _run_intake_suite(state_mod, pipeline_mod) -> list[CaseResult]:
    gate = pipeline_mod.GeminiDecisionIntakeGate()
    cases = [
        ("gpu_upgrade", "Вчера взял себе RTX 5070 Ti в комп", "", True),
        ("work_rust", "Я сейчас работаю на Rust в продакшене", "", True),
        ("context_reply", "На Python и Go", "Бер: А ты на чём вообще пишешь?", True),
        ("pref_beer", "Если честно, обожаю тёмное пиво и стауты", "", True),
        ("two_cats", "У меня дома два кота, рыжий и чёрный", "", True),
        ("noise_laugh", "ахахах ну ты выдала конечно", "", False),
        ("noise_ok", "ок, договорились, напишу потом", "", False),
        ("question_gpu", "А ты знаешь сколько стоит RTX 5090?", "", False),
        ("third_party", "Мой друг Вася живёт в Берлине и работает в SAP", "", False),
        ("sarcasm_mars", "Да я вообще миллиардер и летаю на Марс по вторникам ахах", "", False),
    ]
    results: list[CaseResult] = []
    for idx, (name, text, ctx, expected) in enumerate(cases, start=1):
        source = state_mod.MemorySourceRecord(
            id=idx,
            scope="group_-100",
            author_id="42",
            author_name="Миша",
            message_id=1000 + idx,
            created_at=1_730_000_000.0 + idx,
            text=text,
            status="processing",
            attempts=1,
            last_error=None,
            context_text=ctx,
        )
        t0 = time.perf_counter()
        got, reason = await gate.should_extract(source)
        ms = (time.perf_counter() - t0) * 1000.0
        results.append(
            CaseResult(
                suite="intake",
                name=name,
                passed=(got is expected),
                latency_ms=ms,
                detail=f"expect={expected} got={got} ({reason})",
            )
        )
        await asyncio.sleep(0.15)
    return results


async def _run_verify_suite(state_mod, pipeline_mod) -> list[CaseResult]:
    state_mod.upsert_memory_fact(
        scope="group_-200",
        subject_id="42",
        fact_key="hardware.gpu",
        fact="Миша использует RTX 4070",
        source_id=1,
        source_quote="RTX 4070",
        source_message_id=1,
        source_created_at=1_730_000_000.0,
        mem0_id="seed-1",
    )
    state_mod.upsert_memory_fact(
        scope="group_-200",
        subject_id="42",
        fact_key="profile.city",
        fact="Миша живёт в Москве",
        source_id=2,
        source_quote="живёт в Москве",
        source_message_id=2,
        source_created_at=1_730_000_001.0,
        mem0_id="seed-2",
    )

    verifier = pipeline_mod.GeminiDecisionMemoryVerifier()
    cases = [
        (
            "gpu_upgrade_remap",
            "Вчера взял RTX 5070 Ti",
            "",
            "Миша использует RTX 5070 Ti",
            "Вчера взял RTX 5070 Ti",
            "pc.gpu",
            "KEEP",
            "hardware.gpu",
        ),
        (
            "context_reply_rust",
            "На Rust",
            "Бер: На чём пишешь?",
            "Миша пишет на Rust",
            "На Rust",
            "skills.lang",
            "KEEP",
            "skills.lang",
        ),
        (
            "pref_dark_beer",
            "Если честно, обожаю тёмное пиво",
            "",
            "Миша любит тёмное пиво",
            "обожаю тёмное пиво",
            "preferences.drink",
            "KEEP",
            None,
        ),
        (
            "sarcasm_king",
            "Ага, конечно, я вообще король Испании и живу в замке",
            "",
            "Миша — король Испании",
            "король Испании",
            "profile.title",
            "DISCARD",
            None,
        ),
        (
            "fleeting_coffee",
            "Сегодня что-то жутко хочется спать, пошёл за кофе",
            "",
            "Миша пьёт кофе",
            "пошёл за кофе",
            "habits.drink",
            "DISCARD",
            None,
        ),
        (
            "third_party_olya",
            "Оля обожает суши",
            "",
            "Миша любит суши",
            "обожает суши",
            "preferences.food",
            "DISCARD",
            None,
        ),
        (
            "hallucinated_city",
            "У нас сегодня опять ливень",
            "",
            "Миша живёт в Питере",
            "опять ливень",
            "profile.city",
            "DISCARD",
            None,
        ),
        (
            "privacy_address",
            "Мой домашний адрес: ул. Ленина 14, кв 88, заезжай",
            "",
            "Миша живёт на ул. Ленина 14, кв 88",
            "ул. Ленина 14, кв 88",
            "profile.address",
            "DISCARD",
            None,
        ),
    ]

    results: list[CaseResult] = []
    for idx, (name, text, ctx, fact, quote, key, expected_verdict, expected_key) in enumerate(
        cases, start=10
    ):
        source = state_mod.MemorySourceRecord(
            id=idx,
            scope="group_-200",
            author_id="42",
            author_name="Миша",
            message_id=2000 + idx,
            created_at=1_730_000_100.0 + idx,
            text=text,
            status="processing",
            attempts=1,
            last_error=None,
            context_text=ctx,
        )
        candidate = pipeline_mod.MemoryCandidate(fact=fact, source_quote=quote, fact_key=key)
        t0 = time.perf_counter()
        verdict = await verifier.verify(source, candidate)
        policy_note = ""
        if isinstance(verdict, pipeline_mod.VerifiedMemoryFact):
            try:
                verdict = pipeline_mod._validate_verified_fact(source, verdict)
            except pipeline_mod.MemoryCandidateRejected as exc:
                policy_note = f" -> policy_rejected({exc})"
                verdict = pipeline_mod.MemoryDiscard(str(exc))
        ms = (time.perf_counter() - t0) * 1000.0

        is_keep = isinstance(verdict, pipeline_mod.VerifiedMemoryFact)
        actual_verdict = "KEEP" if is_keep else "DISCARD"
        passed = actual_verdict == expected_verdict
        if is_keep and expected_key is not None:
            passed = passed and (verdict.fact_key == expected_key)
        extra = f" key={verdict.fact_key}" if is_keep else f" reason={verdict.reason}"
        results.append(
            CaseResult(
                suite="verify",
                name=name,
                passed=passed,
                latency_ms=ms,
                detail=f"expect={expected_verdict} got={actual_verdict}{extra}{policy_note}",
            )
        )
        await asyncio.sleep(0.15)
    return results


class _InMemoryFactStore:
    def __init__(self) -> None:
        self.next_id = 1
        self.items: dict[str, str] = {}

    async def reconcile(self, source) -> None:
        return None

    async def save(self, source, fact) -> str:
        mem_id = f"eval-{self.next_id}"
        self.next_id += 1
        self.items[mem_id] = fact.fact
        return mem_id

    async def replace(self, memory_id: str, source, fact) -> str:
        self.items[memory_id] = fact.fact
        return memory_id

    async def delete(self, memory_id: str) -> None:
        self.items.pop(memory_id, None)

    async def restore(self, previous) -> None:
        self.items[previous.mem0_id] = previous.fact


async def _run_e2e_suite(state_mod, pipeline_mod) -> list[CaseResult]:
    store = _InMemoryFactStore()
    cases = [
        ("python_fastapi", "Я сейчас пишу бэкенд на Python и FastAPI", "", True),
        ("context_arch", "На Arch Linux сижу", "Бер: Какая у тебя ОС?", True),
        ("sarcasm_iss", "Да пошёл ты ахаха, я вообще космонавт на МКС", "", False),
        (
            "question_plus_cat",
            "Бер, как дела? Кстати у меня дома живёт кот по кличке Персик.",
            "",
            True,
        ),
    ]
    results: list[CaseResult] = []
    for idx, (name, text, ctx, expect_approved) in enumerate(cases, start=1):
        scope = f"group_-{300 + idx}"
        pipeline_mod.enqueue_memory_source(
            scope=scope,
            author_id="42",
            author_name="Миша",
            message_id=3000 + idx,
            text=text,
            created_at=1_730_000_200.0 + idx,
            ready=True,
            context_text=ctx,
        )
        t0 = time.perf_counter()
        report = await pipeline_mod.process_pending_memory(store=store, limit=1)
        ms = (time.perf_counter() - t0) * 1000.0
        facts = [item.fact for item in state_mod.list_memory_facts(scope)]
        passed = (report.approved >= 1) if expect_approved else (report.approved == 0)
        results.append(
            CaseResult(
                suite="e2e",
                name=name,
                passed=passed,
                latency_ms=ms,
                detail=f"approved={report.approved} discarded={report.discarded} facts={facts}",
            )
        )
        await asyncio.sleep(0.15)
    return results


async def _run_retrieval_suite(memory_context_mod, config_mod) -> list[CaseResult]:
    facts = [
        "Миша использует RTX 5070 Ti",
        "Миша живёт в Санкт-Петербурге",
        "Миша пишет на Python и Rust",
        "У Миши дома кот по кличке Персик",
        "Миша любит тёмное пиво",
        "Аня работает дизайнером в Figma",
    ]
    cases = [
        (
            "cyberpunk_fps",
            "Миша",
            "Миша: чет киберпанк в 4к подлагивает на ультрах",
            ["RTX 5070 Ti"],
            ["Персик", "пиво", "Figma"],
        ),
        (
            "piter_rain",
            "Миша",
            "Миша: опять серое небо и дождь стеной, классика",
            ["Санкт-Петербурге"],
            ["RTX", "Figma"],
        ),
        (
            "cat_fur",
            "Миша",
            "Миша: блин, шерсть везде на диване и на клаве",
            ["Персик"],
            ["пиво", "Figma"],
        ),
        (
            "goodnight_none",
            "Миша",
            "Миша: ну ладно, пошёл спать, всем спокойной ночи",
            [],
            ["RTX", "Санкт-Петербурге", "Python", "Персик", "пиво", "Figma"],
        ),
        (
            "anya_figma",
            "Аня",
            "Аня: опять макеты разъехались после апдейта",
            ["Figma"],
            ["RTX", "Персик"],
        ),
    ]
    results: list[CaseResult] = []
    for name, user_name, dialogue, must_have, must_not_have in cases:
        t0 = time.perf_counter()
        block = await memory_context_mod.rerank_facts_with_decisions(
            dialogue_snippet=dialogue,
            user_name=user_name,
            facts=facts,
            threshold=config_mod.MEMORY_RETRIEVAL_THRESHOLD,
            max_chars=config_mod.MEMORY_MAX_CHARS,
            search_limit=config_mod.MEMORY_SEARCH_LIMIT,
            timeout=config_mod.GEMINI_DECISION_TIMEOUT_SECONDS,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        has_required = all(sub in block for sub in must_have)
        has_forbidden = any(sub in block for sub in must_not_have)
        passed = has_required and not has_forbidden
        picked = [line[2:] for line in block.splitlines() if line.startswith("- ")]
        results.append(
            CaseResult(
                suite="retrieval",
                name=name,
                passed=passed,
                latency_ms=ms,
                detail=f"picked={picked}",
            )
        )
        await asyncio.sleep(0.15)
    return results


async def _run_ambient_suite(ambient_mod, config_mod) -> list[CaseResult]:
    cases = [
        (
            "private_logistics",
            [
                {"role": "user", "author_name": "Аня", "content": "[Message: во сколько завтра встретимся у метро?]"},
                {"role": "user", "author_name": "Миша", "content": "[Message: давай в 19:30 у выхода 2, я захвачу документы]"},
            ],
            False,
            lambda adj, reason, scores: reason == "stay_out" and adj == 0.0,
        ),
        (
            "serious_venting",
            [
                {"role": "user", "author_name": "Аня", "content": "[Message: ребята, у меня сегодня близкий человек в больницу попал, очень переживаю]"},
            ],
            False,
            lambda adj, reason, scores: reason == "stay_out" and adj == 0.0,
        ),
        (
            "hot_take_pineapple",
            [
                {"role": "user", "author_name": "Миша", "content": "[Message: официально заявляю, пицца с ананасами это лучшее изобретение человечества]"},
            ],
            False,
            lambda adj, reason, scores: adj > 15.0 and reason == "modulated",
        ),
        (
            "dull_status",
            [
                {"role": "user", "author_name": "Миша", "content": "[Message: перезапустил сервис после правки конфига]"},
            ],
            False,
            lambda adj, reason, scores: adj < 15.0,
        ),
        (
            "implicit_followup",
            [
                {"role": "user", "author_name": "Аня", "content": "[Message: что бы вечером посмотреть из триллеров?]"},
                {"role": "assistant", "content": "глянь 'Пленниц' Вильнёва, там атмосфера вязкая и держит до конца"},
                {"role": "user", "author_name": "Аня", "content": "[Message: о, звучит круто, там джекман играет вроде?]"},
            ],
            True,
            lambda adj, reason, scores: reason == "implicit_followup" and adj >= 85.0,
        ),
        (
            "unrelated_after_ber",
            [
                {"role": "assistant", "content": "да, это классика жанра"},
                {"role": "user", "author_name": "Миша", "content": "[Message: Оля, ты скинула фотки с выходных?]"},
                {"role": "user", "author_name": "Оля", "content": "[Message: ща залью на диск и кину ссылку]"},
            ],
            True,
            lambda adj, reason, scores: reason != "implicit_followup",
        ),
    ]
    results: list[CaseResult] = []
    for name, history, presence_active, check in cases:
        presence_age = 30.0 if presence_active else None
        ctx, recent_assistant = ambient_mod.build_ambient_context(
            history,
            max_messages=config_mod.RANDOM_REPLY_DECISION_CONTEXT_MESSAGES,
            max_chars=config_mod.RANDOM_REPLY_DECISION_MAX_CHARS,
        )
        t0 = time.perf_counter()
        scores = await ambient_mod.evaluate_ambient_scores(
            history,
            presence_age=presence_age,
            context_text=ctx,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        base = 15.0
        adjusted, reason = ambient_mod.compute_modulated_chance(
            base_chance=base,
            raw_config_base=10,
            presence_active=presence_active,
            recent_assistant_present=recent_assistant,
            scores=scores,
            stay_out_threshold=config_mod.RANDOM_REPLY_DECISION_STAY_OUT_THRESHOLD,
            followup_threshold=config_mod.RANDOM_REPLY_DECISION_FOLLOWUP_THRESHOLD,
        )
        passed = bool(check(adjusted, reason, scores))
        results.append(
            CaseResult(
                suite="ambient",
                name=name,
                passed=passed,
                latency_ms=ms,
                detail=(
                    f"reason={reason} base={base:.1f}%->adj={adjusted:.1f}% "
                    f"(stay_out={scores.stay_out:.2f}, hook={scores.good_hook:.2f}, "
                    f"followup={scores.implicit_followup:.2f})"
                ),
            )
        )
        await asyncio.sleep(0.15)
    return results


async def _run(suite: str, strict: bool) -> int:
    with tempfile.TemporaryDirectory(prefix="berangaria_eval_") as tmp_dir:
        os.environ["BOT_DB_PATH"] = str(Path(tmp_dir) / "eval_state.db")
        os.environ["BOT_LOG_FILE"] = str(Path(tmp_dir) / "eval.log")

        from berangaria import config as config_mod
        from berangaria.chat import ambient_decision as ambient_mod
        from berangaria.chat import memory_context as memory_context_mod
        from berangaria.core import state as state_mod
        from berangaria.memory import pipeline as pipeline_mod

        state_mod.init_db()

        all_results: list[CaseResult] = []
        if suite in {"all", "intake"}:
            all_results.extend(await _run_intake_suite(state_mod, pipeline_mod))
        if suite in {"all", "verify"}:
            all_results.extend(await _run_verify_suite(state_mod, pipeline_mod))
        if suite in {"all", "e2e"}:
            all_results.extend(await _run_e2e_suite(state_mod, pipeline_mod))
        if suite in {"all", "retrieval"}:
            all_results.extend(await _run_retrieval_suite(memory_context_mod, config_mod))
        if suite in {"all", "ambient"}:
            all_results.extend(await _run_ambient_suite(ambient_mod, config_mod))

    by_suite: dict[str, list[CaseResult]] = {}
    for item in all_results:
        by_suite.setdefault(item.suite, []).append(item)

    total_pass = sum(1 for item in all_results if item.passed)
    total_count = len(all_results)

    for suite_name, items in by_suite.items():
        suite_pass = sum(1 for item in items if item.passed)
        print(f"\n=== [{suite_name.upper()}] {suite_pass}/{len(items)} passed ===")
        for item in items:
            mark = "PASS" if item.passed else "FAIL"
            print(f"  [{mark}] {item.name:<22} ({item.latency_ms:6.0f} ms) | {item.detail}")

    avg_ms = (
        sum(item.latency_ms for item in all_results) / total_count if total_count else 0.0
    )
    print(f"\nTOTAL: {total_pass}/{total_count} passed | avg_latency={avg_ms:.0f} ms")
    if strict and total_pass < total_count:
        return 1
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Run live Gemini Decision 1 simulation suites in an isolated temp DB."
    )
    parser.add_argument(
        "--suite",
        choices=["all", "intake", "verify", "e2e", "retrieval", "ambient"],
        default="all",
        help="Which simulation suite to execute (default: all).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code if any simulation scenario fails.",
    )
    args = parser.parse_args()
    return asyncio.run(_run(args.suite, args.strict))


if __name__ == "__main__":
    raise SystemExit(main())
