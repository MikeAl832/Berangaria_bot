import pytest

from berangaria.chat.history_mutations import (
    apply_user_message_edit,
    is_history_row_mutable,
)


def test_edit_updates_unsent_history_row():
    history = [{
        "role": "user",
        "content": "[Owner: Миша] [Time: 01:00] [Message: старый текст]",
        "mid": 10,
        "provider_sent": False,
        "telegram_messages": [{"mid": 10, "text": "старый текст"}],
    }]

    assert apply_user_message_edit(
        history, message_id=10, new_text="новый текст", is_group=True
    ) == "updated"
    assert history[0]["telegram_messages"][0]["text"] == "новый текст"
    assert "[Message: новый текст]" in history[0]["content"]
    assert is_history_row_mutable(history[0])


def test_edit_frozen_after_provider_send():
    history = [{
        "role": "user",
        "content": "[Owner: Миша] [Time: 01:00] [Message: старый]",
        "mid": 10,
        "provider_sent": True,
        "telegram_messages": [{"mid": 10, "text": "старый"}],
    }]
    before = history[0]["content"]
    assert apply_user_message_edit(
        history, message_id=10, new_text="новый", is_group=True
    ) == "frozen"
    assert history[0]["content"] == before


def test_edit_missing_legacy_sent_row_is_frozen():
    history = [{
        "role": "user",
        "content": "[Owner: Миша] [Time: 01:00] [Message: старый]",
        "mid": 10,
        "telegram_messages": [{"mid": 10, "text": "старый"}],
    }]
    assert apply_user_message_edit(
        history, message_id=10, new_text="новый", is_group=True
    ) == "frozen"


@pytest.mark.parametrize(
    "payload",
    [
        r"\1",
        r"\g<0>",
        r"\x",
        r"C:\new\test",
    ],
)
def test_edit_preserves_literal_backslashes_and_regex_escapes(payload):
    history = [{
        "role": "user",
        "content": "[Owner: Миша] [Time: 01:00] [Message: старый текст]",
        "mid": 10,
        "provider_sent": False,
        "telegram_messages": [{"mid": 10, "text": "старый текст"}],
    }]

    assert apply_user_message_edit(
        history, message_id=10, new_text=payload, is_group=True
    ) == "updated"
    assert history[0]["telegram_messages"][0]["text"] == payload
    assert history[0]["content"] == (
        f"[Owner: Миша] [Time: 01:00] [Message: {payload}]"
    )


def test_edit_in_merged_buffer_preserves_backslashes_in_other_messages():
    remaining = r"C:\new\test \1 \g<0> \x"
    history = [{
        "role": "user",
        "content": f"[Owner: Миша] [Time: 01:00] [Message: first\n{remaining}]",
        "mid": 11,
        "provider_sent": False,
        "telegram_messages": [
            {"mid": 10, "text": "first"},
            {"mid": 11, "text": remaining},
        ],
    }]

    assert apply_user_message_edit(
        history, message_id=10, new_text=r"edited \2", is_group=True
    ) == "updated"
    assert history[0]["content"] == (
        f"[Owner: Миша] [Time: 01:00] [Message: edited \\2\n{remaining}]"
    )
