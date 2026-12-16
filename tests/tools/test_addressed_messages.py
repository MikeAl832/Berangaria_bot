from types import SimpleNamespace

import pytest

from berangaria.chat.outgoing_message import OutgoingMessage
from berangaria.tools.dispatch import ToolTurn, handle_send_messages


def test_model_payload_resolves_each_reply_target():
    turn, payload = ToolTurn(), []
    handle_send_messages(turn, payload, {"id": "batch"}, {
        "messages": [
            {"text": "Ответ первому", "reply_to": 12},
            {"text": "Ответ второму", "reply_to": 18},
            {"text": "Общее замечание"},
        ],
    }, {12: 1012, 18: 1018})
    assert payload == []
    assert turn.pending_messages == [
        OutgoingMessage("Ответ первому", 1012, 12),
        OutgoingMessage("Ответ второму", 1018, 18),
        OutgoingMessage("Общее замечание"),
    ]


@pytest.mark.parametrize("target", [999, True, "12", 12.5])
def test_invalid_target_rejects_whole_batch(target):
    turn, payload = ToolTurn(), []
    handle_send_messages(turn, payload, {"id": "batch"}, {
        "messages": [{"text": "Один", "reply_to": 12}, {"text": "Два", "reply_to": target}],
    }, {12: 1012})
    assert turn.pending_messages is None
    assert payload[0]["tool_call_id"] == "batch"
    assert "reply_to" in payload[0]["content"]


def test_addressed_messages_resolves_per_bubble_quotes_and_ignores_invalid():
    turn, payload = ToolTurn(), []
    history = [
        {
            "role": "user",
            "sid": 12,
            "mid": 1012,
            "telegram_messages": [
                {"mid": 1011, "text": "😀 важные слова здесь"},
                {"mid": 1012, "text": "вторая часть"},
            ],
        },
        {
            "role": "user",
            "sid": 18,
            "mid": 1018,
            "telegram_messages": [{"mid": 1018, "text": "точный исходный текст"}],
        },
    ]
    handle_send_messages(
        turn,
        payload,
        {"id": "batch"},
        {
            "messages": [
                {"text": "С цитатой", "reply_to": 12, "quote": "  важные слова  "},
                {"text": "Пересказ", "reply_to": 18, "quote": "неточное совпадение"},
                {"text": "Без цели", "quote": "важные слова"},
                {"text": "Пустая цитата", "reply_to": 18, "quote": "   "},
                {"text": "Не строка", "reply_to": 18, "quote": 123},
            ],
        },
        {12: 1012, 18: 1018},
        history=history,
    )
    assert payload == []
    assert turn.pending_messages == [
        OutgoingMessage("С цитатой", 1011, 12, quote="важные слова", quote_position=3),
        OutgoingMessage("Пересказ", 1018, 18),
        OutgoingMessage("Без цели"),
        OutgoingMessage("Пустая цитата", 1018, 18),
        OutgoingMessage("Не строка", 1018, 18),
    ]


def test_addressed_messages_falls_back_to_current_update_text_for_quote():
    turn, payload = ToolTurn(), []
    update = SimpleNamespace(
        message=SimpleNamespace(message_id=1012, text="😀 текущие слова тут", caption=None)
    )
    handle_send_messages(
        turn,
        payload,
        {"id": "batch"},
        {"messages": [{"text": "Да", "reply_to": 12, "quote": "текущие слова"}]},
        {12: 1012},
        history=[],
        update=update,
    )
    assert payload == []
    assert turn.pending_messages == [
        OutgoingMessage("Да", 1012, 12, quote="текущие слова", quote_position=3),
    ]
