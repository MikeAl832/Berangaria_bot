"""Unit tests for multi-message delay, auto-bubble splitting, and delivery helpers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from berangaria.chat import llm_client, reply_formatting
from berangaria.core import state


def test_multi_message_delay_respects_total_cap(monkeypatch):
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_MIN", 0.5)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_MAX", 2.0)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_TOTAL_CAP", 1.0)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_CHARS_PER_SEC", 10.0)
    monkeypatch.setattr(llm_client.random, "uniform", lambda a, b: 1.0)

    # Already slept up to the cap → no further pause.
    assert llm_client._multi_message_delay_seconds("xxxxxxxx", slept_total=1.0) == 0.0
    # Remaining budget clamps a large base delay.
    delay = llm_client._multi_message_delay_seconds("x" * 100, slept_total=0.6)
    assert 0 < delay <= 0.4


def test_multi_message_delay_scales_with_length(monkeypatch):
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_MIN", 0.1)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_MAX", 5.0)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_TOTAL_CAP", 10.0)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_CHARS_PER_SEC", 20.0)
    monkeypatch.setattr(llm_client.random, "uniform", lambda a, b: 1.0)

    short = llm_client._multi_message_delay_seconds("hi")
    long = llm_client._multi_message_delay_seconds("x" * 80)
    assert short == pytest.approx(0.1)  # clamped to min
    assert long == pytest.approx(4.0)


def test_multi_message_delay_adapts_to_previous_bubble_length(monkeypatch):
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_MIN", 0.5)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_MAX", 3.6)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_DELAY_TOTAL_CAP", 10.0)
    monkeypatch.setattr(llm_client, "MULTI_MESSAGE_CHARS_PER_SEC", 45.0)
    monkeypatch.setattr(llm_client.random, "uniform", lambda a, b: 1.0)

    short_then_short = llm_client._multi_message_delay_seconds("ок", prev_text="привет")
    short_then_long = llm_client._multi_message_delay_seconds(
        "x" * 180, prev_text="Офигеть, дом."
    )
    long_then_short = llm_client._multi_message_delay_seconds(
        "ну и ладно", prev_text="x" * 180
    )
    long_then_long = llm_client._multi_message_delay_seconds(
        "x" * 180, prev_text="x" * 210
    )

    assert short_then_short == pytest.approx(0.5)
    # Short previous bubble caps wait even when next bubble is long (~1.07s).
    assert 0.9 <= short_then_long <= 1.3
    # Long previous bubble gives the reader more time before the next bubble lands.
    assert long_then_short > short_then_long
    assert long_then_long > long_then_short
    assert long_then_long == pytest.approx(3.6)


def test_split_conversational_bubbles_splits_short_chat_paragraphs():
    text = (
        "Офигеть, дом. С видом на своп.\n\n"
        "Ладно, зато аренда бесплатная. Только не проси меня там ничего компилировать"
    )
    assert reply_formatting.split_conversational_bubbles(text) == [
        "Офигеть, дом. С видом на своп.",
        "Ладно, зато аренда бесплатная. Только не проси меня там ничего компилировать",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Просто одно короткое сообщение.",
        "Смотри конфиг:\n\n```nginx\nproxy_read_timeout 3600s;\n```",
        "Две вещи:\n\n- первая\n- вторая",
        "Вот шаги\n\n1. Сделай раз\n2. Сделай два",
        "Цитата\n\n> текст цитаты",
        "# Заголовок\n\nТекст ниже",
        "`git reset --soft HEAD~1`\n\nКоммит уберётся, а файлы останутся.",
        "Коротко:\n\nВсё зависит от нагрузки.",
        ("a" * 281) + "\n\nВторой абзац.",
        "\n\n".join(f"Пузырь {i}" for i in range(6)),
    ],
)
def test_split_conversational_bubbles_keeps_single_or_structured_replies_intact(text):
    assert reply_formatting.split_conversational_bubbles(text) is None


def test_plain_text_blank_line_burst_delivers_as_bubbles_and_preserves_provider_trace(
    monkeypatch,
    tmp_path,
):
    raw_reply = "Офигеть, дом. С видом на своп.\n\nЛадно, зато аренда бесплатная."
    key = "private_777"
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    history = [
        {"role": "user", "sid": 1, "mid": 10, "content": "[Owner: Миша] [Message: ну как дом]"}
    ]
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    fake_resp = SimpleNamespace(
        status_code=200,
        headers={},
        text="",
        json=lambda: {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": raw_reply},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        },
    )

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            return fake_resp

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client, "_multi_message_delay_seconds", lambda *_a, **_kw: 0.0)
    monkeypatch.setattr(llm_client.memory_store, "memory", None)

    sent_calls = []

    async def fake_send_message(**kwargs):
        sent_calls.append(kwargs)
        return SimpleNamespace(message_id=100 + len(sent_calls))

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=777, type="private"),
        effective_user=SimpleNamespace(id=1217938322, first_name="Миша"),
        message=SimpleNamespace(
            message_id=10,
            message_thread_id=None,
            chat=SimpleNamespace(send_action=AsyncMock()),
            reply_text=AsyncMock(),
        ),
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send_message))

    outcome = asyncio.run(
        asyncio.wait_for(
            llm_client.send_llm_request(
                update,
                context,
                key,
                history,
                user_name="Миша",
                user_id=1217938322,
                mentioned=True,
            ),
            timeout=5.0,
        )
    )

    assert outcome == llm_client.TurnOutcome.DELIVERED
    assert len(sent_calls) == 2
    assert sent_calls[0]["text"] == "Офигеть, дом. С видом на своп"
    assert sent_calls[0]["reply_to_message_id"] == 10
    assert sent_calls[1]["text"] == "Ладно, зато аренда бесплатная"
    assert "reply_to_message_id" not in sent_calls[1]

    saved = state.histories[key][-1]
    assert saved["content"] == "Офигеть, дом. С видом на своп\nЛадно, зато аренда бесплатная"
    # Provider transcript stays verbatim to preserve KV-cache prefix.
    assert saved["provider_messages"][-1]["content"] == raw_reply
    state.histories.pop(key, None)


def test_web_search_turn_does_not_auto_split_plain_text_paragraphs(monkeypatch, tmp_path):
    raw_reply = "Кратко по статье: релиз вышел вчера.\n\nОсновные правки касаются скорости."
    key = "private_778"
    monkeypatch.setattr(state, "DB_PATH", str(tmp_path / "state.db"))
    state.init_db()
    history = [
        {"role": "user", "sid": 1, "mid": 11, "content": "[Owner: Миша] [Message: что в статье]"}
    ]
    state.histories[key] = history
    state.chat_tokens.pop(key, None)

    responses = [
        SimpleNamespace(
            status_code=200,
            headers={},
            text="",
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_url",
                                        "arguments": '{"url": "https://example.com/post"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        ),
        SimpleNamespace(
            status_code=200,
            headers={},
            text="",
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": raw_reply},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
            },
        ),
    ]

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            return responses.pop(0)

    async def fake_dispatch(turn, payload_messages, tool_call, *args, **kwargs):
        turn.read_url_calls += 1
        payload_messages.append(
            {"role": "tool", "tool_call_id": tool_call["id"], "content": "Текст статьи"}
        )

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(llm_client, "dispatch_tool_call", fake_dispatch)
    monkeypatch.setattr(llm_client, "STREAMING_ENABLED", False)
    monkeypatch.setattr(llm_client.memory_store, "memory", None)

    sent_calls = []

    async def fake_send_message(**kwargs):
        sent_calls.append(kwargs)
        return SimpleNamespace(message_id=200 + len(sent_calls))

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=778, type="private"),
        effective_user=SimpleNamespace(id=1217938322, first_name="Миша"),
        message=SimpleNamespace(
            message_id=11,
            message_thread_id=None,
            chat=SimpleNamespace(send_action=AsyncMock()),
            reply_text=AsyncMock(),
        ),
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_message=fake_send_message))

    outcome = asyncio.run(
        asyncio.wait_for(
            llm_client.send_llm_request(
                update,
                context,
                key,
                history,
                user_name="Миша",
                user_id=1217938322,
                mentioned=True,
            ),
            timeout=5.0,
        )
    )

    assert outcome == llm_client.TurnOutcome.DELIVERED
    assert len(sent_calls) == 1
    assert "\n\n" in sent_calls[0]["text"]
    state.histories.pop(key, None)
