import asyncio
import copy

import pytest

from berangaria.chat import handlers, llm_client
from berangaria.chat.history_rendering import render_history_for_api
from berangaria.core import state


def _record(history, *, added=None, removed=None):
    return handlers._record_incoming_reaction_change(
        history,
        target_mid=77,
        actor_name="Миша",
        actor_id=42,
        added=added or [],
        removed=removed or [],
    )


def test_reaction_stays_next_to_assistant_before_first_provider_send():
    history = [{
        "role": "assistant",
        "content": "новый ответ",
        "mid": 77,
        "provider_sent": False,
    }]

    assert _record(history, added=["🔥"])
    assert len(history) == 1
    assert history[0]["incoming_reactions"] == [{
        "from": "Миша",
        "from_id": 42,
        "emoji": "🔥",
    }]

    assert _record(history, removed=["🔥"])
    assert len(history) == 1
    assert "incoming_reactions" not in history[0]


@pytest.mark.parametrize("provider_sent", [True, None])
def test_reaction_on_sent_or_legacy_assistant_appends_tail_event(provider_sent):
    target = {"role": "assistant", "content": "старый ответ", "mid": 77}
    if provider_sent is not None:
        target["provider_sent"] = provider_sent
    history = [target]
    before = copy.deepcopy(target)

    assert _record(history, added=["👍"], removed=["🔥"])

    assert target == before
    assert history[1] == {
        "role": "event",
        "event_kind": "incoming_reaction",
        "actor_name": "Миша",
        "actor_id": 42,
        "target_mid": 77,
        "target_excerpt": "старый ответ",
        "added": ["👍"],
        "removed": ["🔥"],
        "provider_sent": False,
    }


def test_tail_reaction_event_preserves_rendered_provider_prefix():
    history = [
        {"role": "user", "content": "привет", "provider_sent": True},
        {
            "role": "assistant",
            "content": "давно отправленный ответ",
            "mid": 77,
            "provider_sent": True,
        },
    ]
    before = render_history_for_api(history)

    assert _record(history, added=["❤️"])
    after = render_history_for_api(history)

    assert after[: len(before)] == before
    assert after[-1]["role"] == "system"
    assert "Миша" in after[-1]["content"]
    assert "❤️" in after[-1]["content"]
    assert "давно отправленный ответ" in after[-1]["content"]


def test_reaction_on_sent_bubble_row_reports_the_exact_bubble():
    target = {
        "role": "assistant",
        "content": "первый\nвторой",
        "mid": 76,
        "provider_sent": True,
        "telegram_messages": [
            {"mid": 76, "text": "первый"},
            {"mid": 77, "text": "второй"},
        ],
    }
    history = [target]
    before = copy.deepcopy(target)

    assert _record(history, added=["🔥"])
    assert target == before
    assert history[-1]["target_mid"] == 77
    assert history[-1]["target_excerpt"] == "второй"
    assert _record(history, removed=["🔥"])
    assert history[-1]["removed"] == ["🔥"]
    assert history[-1]["target_excerpt"] == "второй"


def test_reaction_on_unsent_bubble_row_stays_in_place():
    target = {
        "role": "assistant",
        "content": "первый\nвторой",
        "mid": 76,
        "provider_sent": False,
        "telegram_messages": [
            {"mid": 76, "text": "первый"},
            {"mid": 77, "text": "второй"},
        ],
    }
    history = [target]

    assert _record(history, added=["🔥"])
    assert len(history) == 1
    assert history[0]["incoming_reactions"] == [{
        "from": "Миша",
        "from_id": 42,
        "emoji": "🔥",
    }]


def test_first_provider_send_boundary_is_persisted(isolated_db):
    key = "private_42"
    history = [
        {"role": "assistant", "content": "legacy", "mid": 1},
        {
            "role": "assistant",
            "content": "new",
            "mid": 2,
            "provider_sent": False,
        },
    ]
    state.histories[key] = history
    assert state.save_history(key)

    asyncio.run(llm_client._mark_history_sent_to_provider(history, key=key))

    assert "provider_sent" not in history[0]
    assert history[1]["provider_sent"] is True
    state.histories.clear()
    assert state.load_all_histories() == 1
    assert "provider_sent" not in state.histories[key][0]
    assert state.histories[key][1]["provider_sent"] is True


def test_failed_boundary_persistence_keeps_rows_mutable(monkeypatch):
    key = "private_42"
    history = [{
        "role": "assistant",
        "content": "new",
        "mid": 2,
        "provider_sent": False,
    }]
    state.histories[key] = history
    monkeypatch.setattr(llm_client, "save_history", lambda _key: False)

    with pytest.raises(RuntimeError, match="границу отправки"):
        asyncio.run(llm_client._mark_history_sent_to_provider(history, key=key))

    assert history[0]["provider_sent"] is False


def test_handle_message_reaction_checks_access_on_reaction_actor_and_chat(
    monkeypatch, isolated_db
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from telegram import ReactionTypeEmoji

    monkeypatch.setattr(handlers, "OWNER_USER_ID", 1)
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1, 42])
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])

    key = state.get_history_key(-100, False, 42)
    handlers.histories[key] = [{
        "role": "assistant",
        "content": "ответ в группе",
        "mid": 77,
        "provider_sent": False,
    }]
    save = Mock(return_value=True)
    analytics_calls = []
    monkeypatch.setattr(handlers, "save_history", save)
    monkeypatch.setattr(
        handlers.analytics_store,
        "record_event",
        lambda *args, **kwargs: analytics_calls.append((args, kwargs)),
    )

    # Update carries only message_reaction (no effective_user / effective_chat).
    allowed_update = SimpleNamespace(
        message_reaction=SimpleNamespace(
            chat=SimpleNamespace(id=-100, type="supergroup"),
            user=SimpleNamespace(id=42, first_name="Миша"),
            message_id=77,
            old_reaction=(),
            new_reaction=(ReactionTypeEmoji("🔥"),),
        )
    )
    asyncio.run(handlers.handle_message_reaction(allowed_update, SimpleNamespace()))

    assert handlers.histories[key][0]["incoming_reactions"] == [
        {"from": "Миша", "from_id": 42, "emoji": "🔥"}
    ]
    save.assert_called_once_with(key)
    assert len(analytics_calls) == 1
