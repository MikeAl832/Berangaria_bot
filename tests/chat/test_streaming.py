import asyncio
import json
import logging

import pytest

from berangaria.chat import llm_client
from berangaria.chat.streaming import (
    IncompleteSSEError,
    StreamedCompletionResponse,
    TelegramStreamPreview,
    _safe_error_value,
    provider_error_status,
    stream_chat_completion,
)

# Streaming tests reconstruct SSE; they must not pin the shipped chat slug.
_STREAM_MODEL = "stream-test-model"


def _event(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False)


class _StreamResponse:
    def __init__(self, lines, status_code=200, body=b""):
        self.lines = lines
        self.status_code = status_code
        self.headers = {"Retry-After": "7"}
        self.body = body

    async def aiter_lines(self):
        for line in self.lines:
            yield line

    async def aread(self):
        return self.body


class _StreamContext:
    def __init__(self, response):
        self.response = response

    async def __aenter__(self):
        return self.response

    async def __aexit__(self, *args):
        return None


class _Client:
    def __init__(self, response):
        self.response = response
        self.request = None

    def stream(self, method, url, **kwargs):
        self.request = (method, url, kwargs)
        return _StreamContext(self.response)


def test_stream_aggregates_reasoning_alias_without_previewing_it():
    response = _StreamResponse([
        ": keep-alive",
        _event({"choices": [{"delta": {"role": "assistant", "reasoning": "секрет"}}]}),
        _event({"choices": [{"delta": {"content": "При"}}]}),
        _event({"choices": [{"delta": {"content": "вет"}, "finish_reason": "stop"}]}),
        _event({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
        "data: [DONE]",
    ])
    client = _Client(response)
    previews = []

    async def on_content(text):
        previews.append(text)

    result = asyncio.run(stream_chat_completion(
        client,
        "https://openrouter.ai/api/v1/chat/completions",
        payload={"model": _STREAM_MODEL, "messages": []},
        headers={"Authorization": "Bearer test"},
        on_content=on_content,
    ))

    data = result.json()
    assert data["choices"][0]["message"]["content"] == "Привет"
    assert data["choices"][0]["message"]["reasoning_content"] == "секрет"
    assert previews == ["При", "Привет"]
    assert all("секрет" not in preview for preview in previews)


def test_stream_aggregates_content_without_previewing_reasoning():
    response = _StreamResponse([
        ": keep-alive",
        _event({"choices": [{"delta": {"role": "assistant", "reasoning_content": "секрет"}}]}),
        _event({"choices": [{"delta": {"content": "При"}}]}),
        _event({"choices": [{"delta": {"content": "вет"}, "finish_reason": "stop"}]}),
        _event({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
        "data: [DONE]",
    ])
    client = _Client(response)
    previews = []

    async def on_content(text):
        previews.append(text)

    result = asyncio.run(stream_chat_completion(
        client,
        "https://api.example/chat",
        payload={"model": "test", "messages": []},
        headers={"Authorization": "Bearer test"},
        on_content=on_content,
    ))

    data = result.json()
    assert data["choices"][0]["message"]["content"] == "Привет"
    assert data["choices"][0]["message"]["reasoning_content"] == "секрет"
    assert data["usage"]["prompt_tokens"] == 10
    assert previews == ["При", "Привет"]
    assert all("секрет" not in preview for preview in previews)
    assert client.request[2]["json"]["stream"] is True
    assert client.request[2]["json"]["stream_options"] == {"include_usage": True}


def test_stream_preserves_structured_reasoning_for_tool_continuity():
    detail_chunks = [
        {
            "type": "reasoning.summary",
            "summary": "Нужно проверить актуальный курс.",
            "id": "reasoning-summary-1",
            "format": "xai-responses-v1",
            "index": 0,
        },
        {
            "type": "reasoning.encrypted",
            "data": "encrypted-part",
            "id": "reasoning-encrypted-1",
            "format": "xai-responses-v1",
            "index": 1,
        },
        {
            "type": "reasoning.text",
            "text": "Вызываю поиск.",
            "signature": "sig-1",
            "id": "reasoning-text-1",
            "format": "xai-responses-v1",
            "index": 2,
        },
    ]
    response = _StreamResponse([
        _event({
            "id": "generation-1",
            "model": _STREAM_MODEL,
            "provider": "Meta",
            "choices": [{"delta": {
            "role": "assistant",
            "reasoning": "плоская копия, которую не надо дублировать",
            "reasoning_details": detail_chunks[:2],
        }}]}),
        _event({"choices": [{"delta": {
            "reasoning_details": detail_chunks[2:],
            "tool_calls": [{
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query":"курс"}'},
            }],
        }, "finish_reason": "tool_calls"}]}),
        "data: [DONE]",
    ])
    previews = []

    async def on_content(text):
        previews.append(text)

    result = asyncio.run(stream_chat_completion(
        _Client(response),
        "https://openrouter.ai/api/v1/chat/completions",
        payload={"model": _STREAM_MODEL, "messages": []},
        headers={"Authorization": "Bearer test"},
        on_content=on_content,
    ))

    message = result.json()["choices"][0]["message"]
    assert result.json()["id"] == "generation-1"
    assert result.json()["model"] == _STREAM_MODEL
    assert result.json()["provider"] == "Meta"
    assert "service_tier" not in result.json()
    assert message["reasoning_details"] == detail_chunks
    assert "reasoning_content" not in message
    assert message["tool_calls"][0]["function"]["name"] == "web_search"
    assert previews == []


def test_stream_preserves_openrouter_metadata_from_terminal_chunk():
    metadata = {
        "strategy": "direct",
        "region": "iad",
        "attempt": 1,
        "endpoints": {
            "available": [{
                "provider": "Meta",
                "model": _STREAM_MODEL,
                "selected": True,
            }],
        },
    }
    response = _StreamResponse([
        _event({
            "id": "generation-1",
            "choices": [{
                "delta": {"role": "assistant", "content": "готово"},
                "finish_reason": "stop",
            }],
        }),
        _event({"choices": [], "openrouter_metadata": metadata}),
        "data: [DONE]",
    ])

    result = asyncio.run(stream_chat_completion(
        _Client(response),
        "https://openrouter.ai/api/v1/chat/completions",
        payload={"model": _STREAM_MODEL, "messages": []},
        headers={"X-OpenRouter-Metadata": "enabled"},
    ))

    assert result.json()["openrouter_metadata"] == metadata


def test_stream_reassembles_tool_call_arguments():
    response = _StreamResponse([
        _event({"choices": [{"delta": {"tool_calls": [{
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "web_", "arguments": '{"q":'},
        }]}}]}),
        _event({"choices": [{
            "delta": {"tool_calls": [{
                "index": 0,
                "function": {"name": "search", "arguments": '"кот"}'},
            }]},
            "finish_reason": "tool_calls",
        }]}),
        "data: [DONE]",
    ])

    result = asyncio.run(stream_chat_completion(
        _Client(response),
        "https://api.example/chat",
        payload={},
        headers={},
    ))

    choice = result.json()["choices"][0]
    call = choice["message"]["tool_calls"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert call["id"] == "call_1"
    assert call["function"] == {"name": "web_search", "arguments": '{"q":"кот"}'}


def test_stream_preserves_http_error_for_existing_retry_logic():
    response = _StreamResponse([], status_code=429, body=b"rate limited")

    result = asyncio.run(stream_chat_completion(
        _Client(response),
        "https://api.example/chat",
        payload={},
        headers={},
    ))

    assert result.status_code == 429
    assert result.headers["Retry-After"] == "7"
    assert result.text == "rate limited"


def test_stream_surfaces_error_without_accepting_partial_as_completion(caplog):
    caplog.set_level(logging.WARNING, logger="berangaria.chat.streaming")
    response = _StreamResponse([
        _event({
            "id": "gen-context-1",
            "model": _STREAM_MODEL,
            "provider": "Meta",
            "choices": [{"delta": {"content": "частичный текст"}}],
        }),
        _event({
            "id": "gen-context-1",
            "model": _STREAM_MODEL,
            "provider": "Meta",
            "error": {
                "code": 400,
                "message": "Context length exceeded",
                "metadata": {
                    "error_type": "context_length_exceeded",
                    "provider_code": "context_window_exceeded",
                },
            },
            "choices": [{
                "index": 0,
                "delta": {"content": ""},
                "finish_reason": "error",
            }],
        }),
    ])
    previews = []

    async def on_content(text):
        previews.append(text)

    result = asyncio.run(stream_chat_completion(
        _Client(response),
        "https://openrouter.ai/api/v1/chat/completions",
        payload={},
        headers={},
        on_content=on_content,
    ))

    assert result.status_code == 400
    assert result.json()["error"]["metadata"]["error_type"] == (
        "context_length_exceeded"
    )
    assert result.json()["id"] == "gen-context-1"
    assert previews == ["частичный текст"]
    assert "частичный текст" not in result.text
    assert "provider_code=context_window_exceeded" in caplog.text
    assert "message='Context length exceeded'" in caplog.text


def test_stream_rejects_truncated_success_response():
    response = _StreamResponse([
        _event({
            "id": "gen-truncated-1",
            "choices": [{"delta": {"content": "оборванный ответ"}}],
        }),
    ])

    with pytest.raises(IncompleteSSEError, match="без \\[DONE\\]") as captured:
        asyncio.run(stream_chat_completion(
            _Client(response),
            "https://api.example/chat",
            payload={},
            headers={},
        ))

    assert captured.value.generation_id == "gen-truncated-1"
    assert captured.value.event_count == 1
    assert captured.value.content_chars == len("оборванный ответ")
    assert captured.value.tool_call_count == 0


class _StatusMessage:
    def __init__(self, message_id=500):
        self.message_id = message_id
        self.edits = []

    async def edit_text(self, text, **kwargs):
        self.edits.append(text)


class _Message:
    message_id = 77
    message_thread_id = None

    def __init__(self):
        self.replies = []

    async def reply_text(self, text, **kwargs):
        status = _StatusMessage()
        status.initial_text = text
        self.replies.append(status)
        return status


class _Chat:
    def __init__(self, chat_type):
        self.id = 42
        self.type = chat_type


class _Update:
    def __init__(self, chat_type):
        self.message = _Message()
        self.effective_chat = _Chat(chat_type)


class _Bot:
    def __init__(self):
        self.drafts = []

    async def send_message_draft(self, **kwargs):
        self.drafts.append(kwargs)


class _Context:
    def __init__(self):
        self.bot = _Bot()


def test_private_preview_uses_native_draft_and_minimum_length():
    update, context = _Update("private"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=5,
    )

    asyncio.run(preview.publish("При"))
    asyncio.run(preview.publish("Привет"))

    assert update.message.replies == []
    assert context.bot.drafts == [{
        "chat_id": 42,
        "draft_id": 77,
        "text": "Привет",
    }]


def test_direct_group_turn_waits_for_final_delivery():
    update, context = _Update("supergroup"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("Первый кусок"))
    asyncio.run(preview.publish("Первый кусок ответа"))

    assert update.message.replies == []
    assert preview.status_message is None


def test_ambient_group_turn_does_not_create_preview_message():
    update, context = _Update("supergroup"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("Незаметный ambient ответ"))

    assert update.message.replies == []
    assert context.bot.drafts == []


def test_group_status_message_is_not_turned_into_a_preview():
    """Статусная плашка в группе — обычное сообщение чата.

    Переписывать её кусками ответа значит завести персистентное превью,
    запрещённое для групп: неоднозначный таймаут теряет message_id, и в чате
    остаётся неудаляемый обрывок рядом с финальным ответом.
    """
    update, context = _Update("supergroup"), _Context()
    status = _StatusMessage()
    preview = TelegramStreamPreview(
        update, context, status_message=status,
        interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("Первый кусок"))
    asyncio.run(preview.publish("Первый кусок ответа"))

    assert status.edits == []
    assert context.bot.drafts == []


def test_private_status_message_still_receives_preview():
    update, context = _Update("private"), _Context()
    status = _StatusMessage()
    preview = TelegramStreamPreview(
        update, context, status_message=status,
        interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("Ответ по ходу"))

    assert status.edits == ["Ответ по ходу"]


def test_preview_strips_internal_handles_and_memory_tag():
    """Пользователь не должен видеть, как «печатаются» служебные теги."""
    update, context = _Update("private"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("Как ты писал в [#26], я помню [Context from memory: X]"))

    text = context.bot.drafts[-1]["text"]
    assert "[#26]" not in text
    assert "[Context from memory:" not in text


def test_preview_skips_update_that_is_only_internal_tags():
    update, context = _Update("private"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("[#26]"))

    assert context.bot.drafts == []


def test_preview_suppresses_unclosed_think_and_channel_blocks():
    update, context = _Update("private"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("<think>секретные рассуждения модели"))
    asyncio.run(preview.publish("<THINK>другие рассуждения\nвторая строка"))
    asyncio.run(preview.publish("<|channel>thought\nвнутренний канал"))
    asyncio.run(preview.publish("<|CHANNEL>thought\nвнутренний канал<|im_end|>утечка"))
    assert context.bot.drafts == []

    asyncio.run(preview.publish("<think>секрет</think>Настоящий ответ"))
    assert context.bot.drafts[-1]["text"] == "Настоящий ответ"
    assert all("секрет" not in d["text"] for d in context.bot.drafts)

    asyncio.run(preview.publish("Начало ответа <think>хвост мыслей"))
    assert context.bot.drafts[-1]["text"] == "Начало ответа"

    asyncio.run(preview.publish("Продолжение <|channel>тайна<|foo|>утечка"))
    assert context.bot.drafts[-1]["text"] == "Продолжение"


def test_preview_suppresses_partial_opening_reasoning_tag_at_tail():
    update, context = _Update("private"), _Context()
    preview = TelegramStreamPreview(
        update, context, interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("<"))
    asyncio.run(preview.publish("<think"))
    asyncio.run(preview.publish("<|chan"))
    assert context.bot.drafts == []

    asyncio.run(preview.publish("Привет <th"))
    assert context.bot.drafts[-1]["text"] == "Привет"

    asyncio.run(preview.publish("Привет мир <|ch"))
    assert context.bot.drafts[-1]["text"] == "Привет мир"

    asyncio.run(preview.publish("2 < 3 и всё ок"))
    assert context.bot.drafts[-1]["text"] == "2 < 3 и всё ок"


def test_private_status_message_does_not_leak_unclosed_reasoning():
    update, context = _Update("private"), _Context()
    status = _StatusMessage()
    preview = TelegramStreamPreview(
        update, context, status_message=status,
        interval_seconds=0, min_chars=1,
    )

    asyncio.run(preview.publish("<think>черновик рассуждений"))
    asyncio.run(preview.publish("<|channel>thought\nчерновик"))
    assert status.edits == []

    asyncio.run(preview.publish("<THINK>черновик</THINK>Готовый ответ"))
    assert status.edits == ["Готовый ответ"]


def test_stream_rejects_finish_reason_error_without_error_dict():
    response = _StreamResponse([
        _event({
            "id": "gen-finish-err-1",
            "choices": [{"delta": {"content": "обрезанный ответ"}}],
        }),
        _event({
            "id": "gen-finish-err-1",
            "choices": [{"delta": {}, "finish_reason": "error"}],
        }),
        "data: [DONE]",
    ])

    with pytest.raises(IncompleteSSEError, match="finish_reason='error'") as captured:
        asyncio.run(stream_chat_completion(
            _Client(response),
            "https://api.example/chat",
            payload={},
            headers={},
        ))

    assert captured.value.generation_id == "gen-finish-err-1"
    assert captured.value.event_count == 2
    assert captured.value.content_chars == len("обрезанный ответ")
    assert captured.value.tool_call_count == 0


def test_stream_rejects_finish_reason_error_with_partial_tool_call():
    response = _StreamResponse([
        _event({
            "id": "gen-finish-err-tool",
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_cut",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query":'},
                    }],
                },
                "finish_reason": "error",
            }],
        }),
        "data: [DONE]",
    ])

    with pytest.raises(IncompleteSSEError, match="finish_reason='error'") as captured:
        asyncio.run(stream_chat_completion(
            _Client(response),
            "https://api.example/chat",
            payload={},
            headers={},
        ))

    assert captured.value.generation_id == "gen-finish-err-tool"
    assert captured.value.tool_call_count == 1


def test_shared_error_helpers_deduplicated_and_clamped():
    assert llm_client._safe_error_value is _safe_error_value
    assert _safe_error_value("line1\n  line2\t" + "x" * 200) == (
        "line1 line2 " + "x" * 148
    )
    assert _safe_error_value(None) == "unknown"
    assert provider_error_status({"code": 429}) == 429
    assert provider_error_status({"code": 200}) == 502
    assert provider_error_status({"code": 700}) == 502
    assert provider_error_status({"code": "bad"}) == 502
    assert provider_error_status({}) == 502


def test_stream_http_429_json_error_preserves_structured_diagnostics():
    body = json.dumps({
        "id": "gen-stream-429",
        "error": {
            "code": 429,
            "message": "Rate limit exceeded",
            "metadata": {
                "error_type": "rate_limit_exceeded",
                "provider_code": "rate_limited",
            },
        },
    }).encode("utf-8")
    response = _StreamResponse([], status_code=429, body=body)

    result = asyncio.run(stream_chat_completion(
        _Client(response),
        "https://openrouter.ai/api/v1/chat/completions",
        payload={},
        headers={},
    ))

    summary = llm_client._provider_error_summary(result)
    assert result.status_code == 429
    assert result.data["id"] == "gen-stream-429"
    assert summary == {
        "generation_id": "gen-stream-429",
        "error_type": "rate_limit_exceeded",
        "provider_code": "rate_limited",
        "message": "Rate limit exceeded",
    }


def test_streamed_response_json_parses_text_fallback_only_for_json_objects():
    parsed = StreamedCompletionResponse(
        status_code=429,
        text='{"id": "gen-fallback", "error": {"message": "slow down"}}',
    )
    assert parsed.json() == {
        "id": "gen-fallback",
        "error": {"message": "slow down"},
    }
    assert StreamedCompletionResponse(status_code=500, text="plain text").json() == {}
    assert StreamedCompletionResponse(status_code=500, text="[1, 2]").json() == {}


def test_private_status_preview_updates_turn_status_text_for_later_banner_restore():
    from berangaria.tools.dispatch import ToolTurn, _show_status

    update, context = _Update("private"), _Context()
    status = _StatusMessage()
    turn = ToolTurn()
    turn.status_message = status
    turn.status_text = "🔍 Секунду..."
    preview = TelegramStreamPreview(
        update,
        context,
        status_message=status,
        turn=turn,
        interval_seconds=0,
        min_chars=1,
    )

    asyncio.run(preview.publish("Промежуточный текст"))
    assert turn.status_text == "Промежуточный текст"
    assert status.edits == ["Промежуточный текст"]

    asyncio.run(_show_status(turn, update, "🔍 Секунду..."))
    assert turn.status_text == "🔍 Секунду..."
    assert status.edits == ["Промежуточный текст", "🔍 Секунду..."]
