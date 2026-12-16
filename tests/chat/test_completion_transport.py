import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from telegram.constants import ParseMode
from telegram.error import BadRequest

from berangaria.chat.completion_transport import CompletionRuntime, request_completion
from berangaria.chat.streaming import IncompleteSSEError


class _Client:
    def __init__(self, response):
        self.response = response
        self.posts = []

    async def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self.response


class _JsonResponse:
    status_code = 200

    def __init__(self, data):
        self.headers = {"x-generation-id": "gen-nonstream-error"}
        self.data = data

    def json(self):
        return self.data


def _runtime(stream_callback):
    update = SimpleNamespace(message=SimpleNamespace(message_id=17))
    return CompletionRuntime(
        update=update,
        context=SimpleNamespace(),
        api_url="https://openrouter.test/chat/completions",
        streaming_enabled=True,
        update_interval_seconds=0.8,
        preview_min_chars=12,
        stream_chat_completion=stream_callback,
    )


def test_incomplete_sse_falls_back_to_non_streaming_post():
    fallback_response = object()
    client = _Client(fallback_response)
    payload = {"model": "test", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"Authorization": "Bearer test"}
    turn = SimpleNamespace(status_message=None)
    stream_calls = []

    async def incomplete_stream(*args, **kwargs):
        stream_calls.append((args, kwargs))
        raise IncompleteSSEError("truncated")

    result = asyncio.run(
        request_completion(client, payload, headers, turn, _runtime(incomplete_stream))
    )

    assert result is fallback_response
    assert len(stream_calls) == 1
    assert client.posts == [(
        "https://openrouter.test/chat/completions",
        {"json": payload, "headers": headers},
    )]
    assert "stream" not in payload


def test_unrelated_stream_failure_is_not_hidden_by_fallback():
    client = _Client(object())
    turn = SimpleNamespace(status_message=None)

    async def broken_stream(*args, **kwargs):
        raise RuntimeError("parser bug")

    with pytest.raises(RuntimeError, match="parser bug"):
        asyncio.run(
            request_completion(client, {}, {}, turn, _runtime(broken_stream))
        )

    assert client.posts == []


def test_nonstreaming_http_200_error_body_is_exposed_as_failure():
    response = _JsonResponse({
        "id": "gen-nonstream-error",
        "error": {
            "code": 429,
            "message": "Provider overloaded",
            "metadata": {"error_type": "provider_overloaded"},
        },
    })
    client = _Client(response)

    async def unused_stream(*args, **kwargs):
        raise AssertionError("streaming must stay disabled")

    runtime = replace(_runtime(unused_stream), streaming_enabled=False)

    result = asyncio.run(request_completion(
        client,
        {"model": "test"},
        {},
        SimpleNamespace(status_message=None),
        runtime,
    ))

    assert result.status_code == 429
    assert result.json()["error"]["metadata"]["error_type"] == (
        "provider_overloaded"
    )


def test_explicit_stream_error_does_not_trigger_nonstreaming_fallback():
    client = _Client(object())
    stream_error = _JsonResponse({
        "error": {
            "code": 429,
            "message": "Provider overloaded",
            "metadata": {"error_type": "provider_overloaded"},
        },
    })
    stream_error.status_code = 429

    async def explicit_error(*args, **kwargs):
        return stream_error

    result = asyncio.run(request_completion(
        client,
        {"model": "test"},
        {},
        SimpleNamespace(status_message=None),
        _runtime(explicit_error),
    ))

    assert result is stream_error
    assert client.posts == []


@pytest.mark.parametrize("raw_code", [200, 399, 600, "not-an-int", None])
def test_nonstreaming_in_band_error_clamps_invalid_status_to_502(raw_code):
    error = {"message": "Upstream error"}
    if raw_code is not None:
        error["code"] = raw_code
    client = _Client(_JsonResponse({"id": "gen-clamp", "error": error}))

    async def unused_stream(*args, **kwargs):
        raise AssertionError("streaming must stay disabled")

    runtime = replace(_runtime(unused_stream), streaming_enabled=False)

    result = asyncio.run(request_completion(
        client,
        {"model": "test"},
        {},
        SimpleNamespace(status_message=None),
        runtime,
    ))

    assert result.status_code == 502


def _chat_runtime(chat_type: str, bot: object, stream_callback):
    update = SimpleNamespace(
        message=SimpleNamespace(message_id=17, message_thread_id=None),
        effective_chat=SimpleNamespace(id=555, type=chat_type),
    )
    return CompletionRuntime(
        update=update,
        context=SimpleNamespace(bot=bot),
        api_url="https://openrouter.test/chat/completions",
        streaming_enabled=True,
        update_interval_seconds=0.0,
        preview_min_chars=1,
        stream_chat_completion=stream_callback,
    )


def test_private_streaming_starts_thinking_draft_before_stream_and_formats_html():
    events: list[str] = []

    class _DraftBot:
        def __init__(self):
            self.drafts = []

        async def send_message_draft(self, **kwargs):
            events.append(f"draft:{kwargs['text']}")
            self.drafts.append(kwargs)

    bot = _DraftBot()
    expected = _JsonResponse({"choices": []})

    async def fake_stream(client, url, *, payload, headers, on_content):
        events.append("stream_start")
        await on_content("**Готово** `ok`")
        return expected

    result = asyncio.run(request_completion(
        _Client(object()),
        {"model": "test"},
        {},
        SimpleNamespace(status_message=None),
        _chat_runtime("private", bot, fake_stream),
    ))

    assert result is expected
    assert events == ["draft:", "stream_start", "draft:<b>Готово</b> <code>ok</code>"]
    assert bot.drafts == [
        {"chat_id": 555, "draft_id": 17, "text": ""},
        {
            "chat_id": 555,
            "draft_id": 17,
            "text": "<b>Готово</b> <code>ok</code>",
            "parse_mode": ParseMode.HTML,
        },
    ]


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
def test_group_streaming_never_sends_thinking_or_preview_draft(chat_type):
    class _DraftBot:
        def __init__(self):
            self.drafts = []

        async def send_message_draft(self, **kwargs):
            self.drafts.append(kwargs)

    bot = _DraftBot()
    expected = _JsonResponse({"choices": []})

    async def fake_stream(client, url, *, payload, headers, on_content):
        await on_content("**Групповой ответ**")
        return expected

    result = asyncio.run(request_completion(
        _Client(object()),
        {"model": "test"},
        {},
        SimpleNamespace(status_message=None),
        _chat_runtime(chat_type, bot, fake_stream),
    ))

    assert result is expected
    assert bot.drafts == []


def test_private_streaming_with_existing_status_message_skips_thinking_draft():
    class _DraftBot:
        def __init__(self):
            self.drafts = []

        async def send_message_draft(self, **kwargs):
            self.drafts.append(kwargs)

    class _StatusMessage:
        def __init__(self):
            self.edits = []

        async def edit_text(self, text, **kwargs):
            self.edits.append((text, kwargs))

    bot = _DraftBot()
    status = _StatusMessage()
    turn = SimpleNamespace(status_message=status, status_text="🔍 Секунду...")
    expected = _JsonResponse({"choices": []})

    async def fake_stream(client, url, *, payload, headers, on_content):
        await on_content("Нашёл **ответ**")
        return expected

    result = asyncio.run(request_completion(
        _Client(object()),
        {"model": "test"},
        {},
        turn,
        _chat_runtime("private", bot, fake_stream),
    ))

    assert result is expected
    assert bot.drafts == []
    assert status.edits == [("Нашёл <b>ответ</b>", {"parse_mode": ParseMode.HTML})]
    assert turn.status_text == "Нашёл <b>ответ</b>"


def test_thinking_draft_empty_rejection_still_allows_streamed_html_drafts():
    class _StrictDraftBot:
        def __init__(self):
            self.drafts = []

        async def send_message_draft(self, **kwargs):
            if kwargs["text"] == "":
                raise BadRequest("Bad Request: message text is empty")
            self.drafts.append(kwargs)

    bot = _StrictDraftBot()
    expected = _JsonResponse({"choices": []})

    async def fake_stream(client, url, *, payload, headers, on_content):
        await on_content("**Текст**")
        return expected

    result = asyncio.run(request_completion(
        _Client(object()),
        {"model": "test"},
        {},
        SimpleNamespace(status_message=None),
        _chat_runtime("private", bot, fake_stream),
    ))

    assert result is expected
    assert bot.drafts == [{
        "chat_id": 555,
        "draft_id": 17,
        "text": "<b>Текст</b>",
        "parse_mode": ParseMode.HTML,
    }]
