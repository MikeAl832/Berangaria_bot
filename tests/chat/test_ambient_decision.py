import asyncio
import time
from types import SimpleNamespace

from berangaria.chat import (
    ambient_decision,
    assistant_turn,
    handlers,
    message_queue,
    summarization,
)
from berangaria.chat.ambient_decision import (
    AmbientDecisionOutcome,
    AmbientDecisionScores,
    build_ambient_context,
    compute_modulated_chance,
    decide_ambient_reply,
)
from berangaria.chat.turn_outcome import TurnOutcome
from berangaria.core import state
from berangaria.core.decisions import (
    DecisionResponse,
    DecisionTransientError,
    DecisionUsage,
    NoulAnswer,
)


def test_build_ambient_context_strips_tags_and_detects_assistant_presence():
    history = [
        {"role": "system", "content": "summary"},
        {"role": "user", "author_name": "Аня", "content": "[User: Аня] [Time: 10:00] [Message: привет]"},
        {"role": "assistant", "content": "чё каво"},
        {"role": "user", "author_name": "Миша", "content": "[User: Миша] [Time: 10:01] [Message: да вот чиним память]"},
    ]

    text, recent_assistant = build_ambient_context(history, max_messages=6, max_chars=1600)

    assert recent_assistant is True
    assert "[Аня]: привет" in text
    assert "[Бер]: чё каво" in text
    assert "[Миша]: да вот чиним память" in text
    assert "[Time:" not in text


def test_build_ambient_context_drops_stale_messages_older_than_max_age():
    history = [
        {"role": "user", "author_name": "Аня", "created_at": 1000.0, "content": "[Message: старая шутка]"},
        {"role": "assistant", "created_at": 1020.0, "content": "старый ответ бер"},
        {"role": "user", "author_name": "Миша", "created_at": 1500.0, "content": "[Message: свежая реплика]"},
        {"role": "user", "author_name": "Миша", "created_at": 1600.0, "content": "[Message: у меня 5070 ti]"},
    ]

    text, recent_assistant = build_ambient_context(
        history,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )

    assert recent_assistant is False
    assert "старая шутка" not in text
    assert "старый ответ бер" not in text
    assert "[Миша]: свежая реплика" in text
    assert "[Миша]: у меня 5070 ti" in text


def test_memory_context_snippet_drops_stale_history_but_keeps_explicit_reply():
    key = "group_-999"
    state.histories[key] = [
        {"role": "user", "author_name": "Миша", "created_at": 1000.0, "content": "[Message: старый тест]"},
        {"role": "user", "author_name": "Аня", "created_at": 1500.0, "content": "[Message: какую карту взял?]"},
    ]
    try:
        snippet = message_queue._build_memory_context_snippet(
            key,
            "-999_42",
            "Олег",
            "какой у тебя корпус?",
            user_name="Миша",
            max_messages=4,
            current_created_at=1600.0,
            max_age_seconds=300.0,
        )
    finally:
        state.histories.pop(key, None)

    assert "старый тест" not in snippet
    assert "Аня: какую карту взял?" in snippet
    assert "[Ответ на Олег]: какой у тебя корпус?" in snippet


def test_compute_modulated_chance_handles_stay_out_hook_and_followup():
    stay_out, reason = compute_modulated_chance(
        base_chance=20.0,
        raw_config_base=10,
        presence_active=False,
        recent_assistant_present=False,
        scores=AmbientDecisionScores(stay_out=0.82, good_hook=0.90, implicit_followup=0.10),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert stay_out == 0.0
    assert reason == "stay_out"

    boosted, reason = compute_modulated_chance(
        base_chance=15.0,
        raw_config_base=10,
        presence_active=True,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.75, good_hook=0.40, implicit_followup=0.88),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert boosted >= 85.0
    assert reason == "implicit_followup"

    guaranteed, reason = compute_modulated_chance(
        base_chance=3.18,
        raw_config_base=10,
        presence_active=True,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.04, good_hook=0.79, implicit_followup=0.97),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert guaranteed == 100.0
    assert reason == "implicit_followup"

    # Without active bot presence, implicit_followup must not bypass stay_out or boost.
    no_presence, reason = compute_modulated_chance(
        base_chance=10.0,
        raw_config_base=10,
        presence_active=False,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.10, good_hook=0.85, implicit_followup=0.92),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert reason == "modulated"
    assert no_presence > 15.0


def test_decide_ambient_reply_respects_random_zero(monkeypatch):
    monkeypatch.setattr(state, "random_reply_chance", 0)
    token = state.record_group_activity(-100)

    async def fail_if_called(**kwargs):
        raise AssertionError("Decisions API must not be called when /random 0")

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", fail_if_called)

    outcome = asyncio.run(
        decide_ambient_reply(
            chat_id=-100,
            activity_token=token,
            previous_history=[],
            history_with_current=[{"role": "user", "author_name": "Миша", "content": "привет всем"}],
            current_created_at=1000.0,
            mode="modulate",
        )
    )
    assert outcome.should_reply is False
    assert outcome.reason == "disabled"


def test_decide_ambient_reply_gate_and_fallback(monkeypatch):
    monkeypatch.setattr(state, "random_reply_chance", 100)
    token = state.record_group_activity(-100)
    history = [{"role": "user", "author_name": "Миша", "content": "[User: Миша] [Message: обсудим завтрашний митап]"}]

    async def fake_eval(**kwargs):
        return DecisionResponse(
            answers={
                "should_stay_out": NoulAnswer(0.85, 0.85),
                "good_hook": NoulAnswer(0.50, 0.50),
                "implicit_followup": NoulAnswer(0.05, 0.95),
            },
            usage=DecisionUsage(40),
        )

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", fake_eval)
    gated = asyncio.run(
        decide_ambient_reply(
            chat_id=-100,
            activity_token=token,
            previous_history=[],
            history_with_current=history,
            current_created_at=1000.0,
            mode="gate",
        )
    )
    assert gated.should_reply is False
    assert gated.reason == "stay_out"

    async def boom(**kwargs):
        raise DecisionTransientError("timeout")

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", boom)
    monkeypatch.setattr(ambient_decision.random, "random", lambda: 0.0)
    fallback = asyncio.run(
        decide_ambient_reply(
            chat_id=-100,
            activity_token=token,
            previous_history=[],
            history_with_current=history,
            current_created_at=1000.0,
            mode="modulate",
        )
    )
    assert fallback.should_reply is True
    assert fallback.reason == "fallback"


def test_process_buffered_messages_releases_turn_lock_and_drops_stale_ambient(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(message_queue, "RANDOM_REPLY_DECISION_MODE", "modulate")
    monkeypatch.setattr(handlers, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers, "is_bot_mentioned", lambda *args: (False, ""))
    monkeypatch.setattr(handlers, "enqueue_memory_source", lambda **kwargs: None)
    monkeypatch.setattr(handlers, "release_memory_sources", lambda source_ids: None)

    lock_was_free_during_decision = False
    llm_called = False

    async def fake_decide_ambient(**kwargs):
        nonlocal lock_was_free_during_decision
        lock_was_free_during_decision = not state.get_turn_lock("group_-100").locked()
        # Simulate new group activity arriving while Decisions HTTP call is in flight.
        state.record_group_activity(-100)
        return AmbientDecisionOutcome(True, "modulated", 20.0, 50.0)

    async def fake_llm(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        return TurnOutcome.DELIVERED

    monkeypatch.setattr(handlers, "decide_ambient_reply", fake_decide_ambient)
    monkeypatch.setattr(handlers, "send_llm_request", fake_llm)
    monkeypatch.setattr(state, "random_reply_chance", 20)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-100, type="supergroup"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(
            message_id=777, date=None, forward_origin=None, reply_to_message=None
        ),
    )

    async def run():
        await handlers.queue_message(
            update, SimpleNamespace(), "кто-нибудь видел новый релиз python?"
        )
        await state.message_buffer["-100_42"]["task"]

    asyncio.run(run())
    assert lock_was_free_during_decision is True
    assert llm_called is False
    assert not state.get_turn_lock("group_-100").locked()
    assert -100 not in state.bot_presence_started_at


def test_ambient_delivery_does_not_refresh_bot_presence(monkeypatch, isolated_db):
    monkeypatch.setattr(message_queue, "RANDOM_REPLY_DECISION_MODE", "modulate")
    monkeypatch.setattr(handlers, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers, "is_bot_mentioned", lambda *args: (False, ""))
    monkeypatch.setattr(handlers, "enqueue_memory_source", lambda **kwargs: None)
    monkeypatch.setattr(handlers, "release_memory_sources", lambda source_ids: None)
    monkeypatch.setattr(state, "random_reply_chance", 20)

    llm_called = False

    async def fake_decide_ambient(**kwargs):
        return AmbientDecisionOutcome(True, "modulated", 20.0, 50.0)

    async def fake_llm(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        return TurnOutcome.DELIVERED

    monkeypatch.setattr(handlers, "decide_ambient_reply", fake_decide_ambient)
    monkeypatch.setattr(handlers, "send_llm_request", fake_llm)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-200, type="supergroup"),
        effective_user=SimpleNamespace(id=42, first_name="Миша"),
        message=SimpleNamespace(
            message_id=778, date=None, forward_origin=None, reply_to_message=None
        ),
    )

    async def run():
        await handlers.queue_message(
            update, SimpleNamespace(), "ну и жара сегодня на улице"
        )
        await state.message_buffer["-200_42"]["task"]

    asyncio.run(run())
    assert llm_called is True
    assert -200 not in state.bot_presence_started_at
    assert -200 in state.random_reply_cooldown
    assert time.monotonic() - state.random_reply_cooldown[-200] < 5.0


def test_implicit_followup_requires_minimum_hook():
    chance, reason = compute_modulated_chance(
        base_chance=10.0,
        raw_config_base=10,
        presence_active=True,
        recent_assistant_present=True,
        scores=AmbientDecisionScores(stay_out=0.21, good_hook=0.26, implicit_followup=0.91),
        stay_out_threshold=0.68,
        followup_threshold=0.80,
    )
    assert reason == "modulated"
    assert chance < 5.0


def test_unmentioned_other_bot_message_skips_ambient_evaluation(
    monkeypatch, isolated_db
):
    monkeypatch.setattr(message_queue, "RANDOM_REPLY_DECISION_MODE", "modulate")
    monkeypatch.setattr(handlers, "MESSAGE_DEBOUNCE_SECONDS", 0)
    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers, "is_bot_mentioned", lambda *args: (False, ""))
    monkeypatch.setattr(handlers, "enqueue_memory_source", lambda **kwargs: None)
    monkeypatch.setattr(handlers, "release_memory_sources", lambda source_ids: None)
    monkeypatch.setattr(state, "random_reply_chance", 100)

    ambient_called = False
    llm_called = False

    async def fail_decide_ambient(**kwargs):
        nonlocal ambient_called
        ambient_called = True
        return AmbientDecisionOutcome(True, "modulated", 100.0, 100.0)

    async def fail_llm(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        return TurnOutcome.DELIVERED

    monkeypatch.setattr(handlers, "decide_ambient_reply", fail_decide_ambient)
    monkeypatch.setattr(handlers, "send_llm_request", fail_llm)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-300, type="supergroup"),
        effective_user=SimpleNamespace(id=777, first_name="Media Downloader", is_bot=True),
        message=SimpleNamespace(
            message_id=779, date=None, forward_origin=None, reply_to_message=None
        ),
    )

    async def run():
        await handlers.queue_message(
            update,
            SimpleNamespace(),
            "Источник",
            media_description="короткий ролик с котиком",
            media_kind="video",
        )
        await state.message_buffer["-300_777"]["task"]

    asyncio.run(run())
    assert ambient_called is False
    assert llm_called is False
    assert len(state.histories.get("group_-300") or []) == 1
    assert state.histories["group_-300"][0]["author_kind"] == "bot"


def test_save_assistant_turn_persists_created_at_and_expires_in_ambient_context(
    monkeypatch, isolated_db
):
    key = "group_-401"
    history = [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 990.0,
            "content": "[User: Аня] [Time: 10:00] [Message: старый вопрос]",
        }
    ]
    state.histories[key] = history
    monkeypatch.setattr(assistant_turn.time, "time", lambda: 1000.0)

    saved = asyncio.run(
        assistant_turn.save_assistant_turn(
            "старый ответ бер",
            turn=SimpleNamespace(reactions_made=[], stickers_made=[]),
            key=key,
            history=history,
        )
    )
    assert saved is not None
    assert saved["created_at"] == 1000.0

    history.append(
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1600.0,
            "content": "[User: Миша] [Time: 10:10] [Message: новая тема после тишины]",
        }
    )

    text, recent_assistant = build_ambient_context(
        history,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )

    assert recent_assistant is False
    assert "старый ответ бер" not in text
    assert "[Бер]:" not in text
    assert "старый вопрос" not in text
    assert "[Миша]: новая тема после тишины" in text


def test_save_assistant_turn_expires_in_memory_context_snippet(
    monkeypatch, isolated_db
):
    key = "group_-402"
    history = [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 990.0,
            "content": "[User: Аня] [Time: 10:00] [Message: старый вопрос]",
        }
    ]
    state.histories[key] = history
    monkeypatch.setattr(assistant_turn.time, "time", lambda: 1000.0)

    asyncio.run(
        assistant_turn.save_assistant_turn(
            "древний ответ бер",
            turn=SimpleNamespace(reactions_made=[], stickers_made=[]),
            key=key,
            history=history,
        )
    )

    stale_snippet = message_queue._build_memory_context_snippet(
        key,
        "-402_42",
        None,
        None,
        user_name="Миша",
        max_messages=4,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert "древний ответ бер" not in stale_snippet
    assert "Бер:" not in stale_snippet
    assert stale_snippet == ""

    fresh_snippet = message_queue._build_memory_context_snippet(
        key,
        "-402_42",
        None,
        None,
        user_name="Миша",
        max_messages=4,
        current_created_at=1200.0,
        max_age_seconds=300.0,
    )
    assert "Бер: древний ответ бер" in fresh_snippet


def test_legacy_undated_assistant_rows_respect_max_age_bounds(isolated_db):
    stale_history = [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 1000.0,
            "content": "[Message: старая реплика]",
        },
        {"role": "assistant", "content": "легаси старый ответ"},
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1500.0,
            "content": "[Message: свежая реплика]",
        },
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1600.0,
            "content": "[Message: текущая реплика]",
        },
    ]

    text, recent_assistant = build_ambient_context(
        stale_history,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert recent_assistant is False
    assert "легаси старый ответ" not in text
    assert "[Миша]: свежая реплика" in text

    # Standalone legacy assistant row with no earlier dated turn must fail closed.
    orphan_history = [
        {"role": "assistant", "content": "древний ответ без даты"},
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1600.0,
            "content": "[Message: текущая реплика]",
        },
    ]
    orphan_text, orphan_assistant = build_ambient_context(
        orphan_history,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert orphan_assistant is False
    assert "древний ответ без даты" not in orphan_text

    # Legacy assistant row after a fresh dated turn is chronologically fresh.
    bounded_fresh = [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 1500.0,
            "content": "[Message: свежий вопрос]",
        },
        {"role": "assistant", "content": "свежий легаси ответ"},
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1600.0,
            "content": "[Message: текущая реплика]",
        },
    ]
    fresh_text, fresh_assistant = build_ambient_context(
        bounded_fresh,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert fresh_assistant is True
    assert "[Бер]: свежий легаси ответ" in fresh_text

    # Same fail-closed rule applies to _build_memory_context_snippet.
    key = "group_-403"
    state.histories[key] = stale_history[:-1]
    snippet = message_queue._build_memory_context_snippet(
        key,
        "-403_42",
        None,
        None,
        user_name="Миша",
        max_messages=4,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert "легаси старый ответ" not in snippet
    assert "Миша: свежая реплика" in snippet


def test_real_summary_and_chat_event_excluded_from_ambient_and_memory_snippet(
    monkeypatch, isolated_db
):
    class SummaryClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, json, headers):
            return summarization.httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Секретное резюме про RTX 5070 Ti"}}
                    ]
                },
                request=summarization.httpx.Request("POST", url),
            )

    monkeypatch.setattr(summarization.httpx, "AsyncClient", SummaryClient)
    monkeypatch.setattr(summarization, "SUMMARY_INTERVAL", 1)
    monkeypatch.setattr(summarization.time, "time", lambda: 1550.0)

    seed = [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 900.0,
            "content": "[User: Аня] [Time: 09:00] [Message: старое сообщение]",
            "sid": 1,
        },
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1560.0,
            "content": "[User: Миша] [Time: 10:00] [Message: свежее обсуждение]",
            "sid": 2,
        },
    ]
    summarized = asyncio.run(summarization.summarize_history(seed))
    summary_entry = summarized[0]
    assert summary_entry["created_at"] == 1550.0
    assert summary_entry["is_summary"] is True

    key = "group_-404"
    state.histories[key] = list(summarized)

    monkeypatch.setattr(handlers, "_check_access_permissions", lambda *args: True)
    monkeypatch.setattr(handlers.time, "time", lambda: 1580.0)

    async def noop_llm(*args, **kwargs):
        return TurnOutcome.DELIVERED

    monkeypatch.setattr(handlers, "send_llm_request", noop_llm)
    chat = SimpleNamespace(id=-404, type="supergroup", title="Группа")
    event_msg = SimpleNamespace(
        chat=chat,
        from_user=SimpleNamespace(id=42, first_name="Миша", is_bot=False),
        message_id=801,
        date=None,
        new_chat_title="Новое имя чата",
        delete_chat_photo=False,
        new_chat_photo=None,
    )
    event_update = SimpleNamespace(
        message=event_msg,
        effective_chat=chat,
        effective_user=event_msg.from_user,
    )
    asyncio.run(handlers.handle_chat_event(event_update, SimpleNamespace(bot=SimpleNamespace(id=999))))

    event_entry = state.histories[key][-1]
    assert event_entry["created_at"] == 1580.0
    assert event_entry["is_event"] is True

    snippet = message_queue._build_memory_context_snippet(
        key,
        "-404_42",
        None,
        None,
        user_name="Миша",
        max_messages=6,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert "Секретное резюме" not in snippet
    assert "Previous conversation summary" not in snippet
    assert "Новое имя чата" not in snippet
    assert "changed the group name" not in snippet
    assert "Миша: свежее обсуждение" in snippet

    history_with_current = list(state.histories[key]) + [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 1600.0,
            "content": "[User: Аня] [Time: 10:02] [Message: погнали играть]",
        }
    ]
    ambient_text, recent_assistant = build_ambient_context(
        history_with_current,
        max_messages=8,
        max_chars=1600,
        current_created_at=1600.0,
        max_age_seconds=300.0,
    )
    assert recent_assistant is False
    assert "Секретное резюме" not in ambient_text
    assert "Previous conversation summary" not in ambient_text
    assert "Новое имя чата" not in ambient_text
    assert "[без текста]" not in ambient_text
    assert "[Миша]: свежее обсуждение" in ambient_text
    assert "[Аня]: погнали играть" in ambient_text


def test_recent_summary_timestamp_does_not_reset_ambient_idle_gap(monkeypatch):
    monkeypatch.setattr(state, "random_reply_chance", 10)
    monkeypatch.setattr(ambient_decision.random, "random", lambda: 0.99)
    token = state.record_group_activity(-405)
    previous_history = [
        {
            "role": "user",
            "content": "[Previous conversation summary: старая тема]",
            "created_at": 995.0,
            "is_summary": True,
        },
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 400.0,
            "content": "[User: Аня] [Time: 09:00] [Message: давно писал]",
        },
    ]

    outcome = asyncio.run(
        decide_ambient_reply(
            chat_id=-405,
            activity_token=token,
            previous_history=previous_history,
            history_with_current=[
                *previous_history,
                {
                    "role": "user",
                    "author_name": "Миша",
                    "created_at": 1000.0,
                    "content": "[User: Миша] [Time: 09:10] [Message: всем привет]",
                },
            ],
            current_created_at=1000.0,
            mode="off",
        )
    )
    # 600s idle gap should boost chance (30.0%), not treat the 5s-old summary as user chatter (<2%).
    assert outcome.base_chance >= 25.0


def test_assistant_reply_mentioning_event_or_summary_tags_is_preserved(isolated_db):
    key = "group_-406"
    history = [
        {
            "role": "user",
            "author_name": "Аня",
            "created_at": 1500.0,
            "content": "[User: Аня] [Time: 10:00] [Message: что упало в логах?]",
        },
        {
            "role": "assistant",
            "created_at": 1510.0,
            "content": "В логе написано [Event: timeout]",
        },
        {
            "role": "assistant",
            "created_at": 1515.0,
            "content": "[Previous conversation summary: это просто шутка бота]",
        },
    ]
    state.histories[key] = list(history)

    ambient_text, recent_assistant = build_ambient_context(
        [
            *history,
            {
                "role": "user",
                "author_name": "Миша",
                "created_at": 1520.0,
                "content": "[User: Миша] [Time: 10:01] [Message: понял, гляну]",
            },
        ],
        max_messages=8,
        max_chars=1600,
        current_created_at=1520.0,
        max_age_seconds=300.0,
    )
    assert recent_assistant is True
    assert "[Бер]: В логе написано [Event: timeout]" in ambient_text
    assert "[Бер]: [Previous conversation summary: это просто шутка бота]" in ambient_text

    snippet = message_queue._build_memory_context_snippet(
        key,
        "-406_42",
        None,
        None,
        user_name="Миша",
        max_messages=6,
        current_created_at=1520.0,
        max_age_seconds=300.0,
    )
    assert "Бер: В логе написано [Event: timeout]" in snippet
    assert "Бер: [Previous conversation summary: это просто шутка бота]" in snippet


def test_decide_ambient_reply_gate_weak_hook_and_debug_logging(monkeypatch, caplog):
    monkeypatch.setattr(state, "random_reply_chance", 100)
    token = state.record_group_activity(-407)
    state.mark_bot_present(-407)
    history = [
        {"role": "assistant", "created_at": 990.0, "content": "ну давай"},
        {
            "role": "user",
            "author_name": "Миша",
            "created_at": 1000.0,
            "content": "[User: Миша] [Message: ага точно]",
        },
    ]

    async def fake_eval(**kwargs):
        return DecisionResponse(
            answers={
                "should_stay_out": NoulAnswer(0.10, 0.90),
                "good_hook": NoulAnswer(0.25, 0.75),
                "implicit_followup": NoulAnswer(0.95, 0.95),
            },
            usage=DecisionUsage(40),
        )

    monkeypatch.setattr(ambient_decision, "evaluate_decisions", fake_eval)

    monkeypatch.setattr(ambient_decision, "FULL_DEBUG_LOGS", False)
    with caplog.at_level("DEBUG", logger=ambient_decision.logger.name):
        outcome = asyncio.run(
            decide_ambient_reply(
                chat_id=-407,
                activity_token=token,
                previous_history=history[:-1],
                history_with_current=history,
                current_created_at=1000.0,
                mode="gate",
            )
        )
    assert outcome.should_reply is False
    assert outcome.reason == "weak_hook"
    assert outcome.adjusted_chance == 0.0
    assert "Ambient[gate]:" in caplog.text
    assert "reason=weak_hook" in caplog.text
    assert "msg=" not in caplog.text

    caplog.clear()
    monkeypatch.setattr(ambient_decision, "FULL_DEBUG_LOGS", True)
    with caplog.at_level("DEBUG", logger=ambient_decision.logger.name):
        mod_outcome = asyncio.run(
            decide_ambient_reply(
                chat_id=-407,
                activity_token=token,
                previous_history=history[:-1],
                history_with_current=history,
                current_created_at=1000.0,
                mode="modulate",
            )
        )
    assert mod_outcome.reason == "always"
    assert "Ambient[modulate]:" in caplog.text
    assert "adj=100.00%" in caplog.text
    assert "msg='[Миша]: ага точно'" in caplog.text
