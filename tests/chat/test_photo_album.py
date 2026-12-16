"""Album gather + single multi-image vision call for Telegram media groups."""

import asyncio

from berangaria.chat import handlers
from berangaria.chat.media_handlers import album_cache_key
from berangaria.core import state
from berangaria.media import vision


class _PhotoSize:
    def __init__(self, file_id, file_unique_id):
        self.file_id = file_id
        self.file_unique_id = file_unique_id


class _Message:
    def __init__(self, *, media_group_id, photos, caption="", message_id=1):
        self.media_group_id = media_group_id
        self.photo = photos
        self.caption = caption
        self.message_id = message_id
        self.date = None
        self.reply_to_message = None
        self.forward_origin = None
        self.replies = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class _User:
    id = 1
    first_name = "Tester"


class _Chat:
    id = 42
    type = "private"


class _Update:
    def __init__(self, message):
        self.message = message
        self.effective_user = _User()
        self.effective_chat = _Chat()


class _Bot:
    id = 999


class _Context:
    bot = _Bot()


def _clear_album_state():
    handlers._album_buffer.clear()
    state.media_description_cache.clear()


def test_album_photos_one_gemini_call(monkeypatch):
    """Several media_group photos → one describe_images, one queue_message."""
    _clear_album_state()
    monkeypatch.setattr(handlers, "VISION_MODE", True)
    monkeypatch.setattr(handlers, "IMAGE_VISION_PROVIDER", "gemini")
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALBUM_GATHER_SECONDS", 0.05)

    describe_calls = []
    queued = []

    async def fake_download(file_id, context, return_bytes=False, **kwargs):
        return (f"bytes-{file_id}".encode(), "image/jpeg")

    async def fake_describe(images, caption=""):
        describe_calls.append((list(images), caption))
        return "общее описание альбома"

    async def fake_queue(update, context, text, media_description=None, media_kind=None):
        queued.append({
            "text": text,
            "media_description": media_description,
            "media_kind": media_kind,
            "message_id": update.message.message_id,
        })

    monkeypatch.setattr(handlers, "download_media_as_base64", fake_download)
    monkeypatch.setattr(handlers, "describe_images", fake_describe)
    monkeypatch.setattr(handlers, "queue_message", fake_queue)

    photos_a = [_PhotoSize("f1", "u1")]
    photos_b = [_PhotoSize("f2", "u2")]
    photos_c = [_PhotoSize("f3", "u3")]

    u1 = _Update(_Message(media_group_id="mg99", photos=photos_a, caption="", message_id=10))
    u2 = _Update(_Message(media_group_id="mg99", photos=photos_b, caption="кот и пёс", message_id=11))
    u3 = _Update(_Message(media_group_id="mg99", photos=photos_c, caption="", message_id=12))
    ctx = _Context()

    async def run():
        await handlers.handle_media(u1, ctx)
        await handlers.handle_media(u2, ctx)
        await handlers.handle_media(u3, ctx)
        # Wait for album gather timer + processing.
        await asyncio.sleep(0.2)

    asyncio.run(run())

    assert len(describe_calls) == 1
    images, caption = describe_calls[0]
    assert len(images) == 3
    assert caption == "кот и пёс"
    assert len(queued) == 1
    assert queued[0]["media_description"] == "общее описание альбома"
    assert queued[0]["text"] == "кот и пёс"
    assert queued[0]["media_kind"] == "image"
    # Caption-bearing update is preferred for queueing.
    assert queued[0]["message_id"] == 11

    # Cache key covers the whole album.
    cache_key = album_cache_key(["u1", "u2", "u3"])
    assert state.get_cached_media_description(cache_key) == "общее описание альбома"


def test_single_photo_still_uses_describe_image_bytes(monkeypatch):
    _clear_album_state()
    monkeypatch.setattr(handlers, "VISION_MODE", True)
    monkeypatch.setattr(handlers, "IMAGE_VISION_PROVIDER", "gemini")
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])

    describe_images_calls = []
    single_calls = []
    queued = []

    async def fake_download(file_id, context, return_bytes=False, **kwargs):
        return (b"solo", "image/jpeg")

    async def fake_single(image_bytes, mime, caption=""):
        single_calls.append((image_bytes, mime, caption))
        return "одно фото"

    async def fake_multi(images, caption=""):
        describe_images_calls.append(images)
        return "не должно"

    async def fake_queue(update, context, text, media_description=None, media_kind=None):
        queued.append(media_description)

    monkeypatch.setattr(handlers, "download_media_as_base64", fake_download)
    monkeypatch.setattr(handlers, "describe_image_bytes", fake_single)
    monkeypatch.setattr(handlers, "describe_images", fake_multi)
    monkeypatch.setattr(handlers, "queue_message", fake_queue)

    msg = _Message(media_group_id=None, photos=[_PhotoSize("fx", "ux")], caption="hi")
    asyncio.run(handlers.handle_media(_Update(msg), _Context()))

    assert len(single_calls) == 1
    assert describe_images_calls == []
    assert queued == ["одно фото"]


def test_album_cache_hit_skips_vision(monkeypatch):
    _clear_album_state()
    monkeypatch.setattr(handlers, "VISION_MODE", True)
    monkeypatch.setattr(handlers, "IMAGE_VISION_PROVIDER", "gemini")
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALBUM_GATHER_SECONDS", 0.05)

    cache_key = album_cache_key(["a", "b"])
    state.cache_media_description(cache_key, "из кэша")

    describe_calls = []
    downloads = []
    queued = []

    async def fake_download(*args, **kwargs):
        downloads.append(1)
        return (b"x", "image/jpeg")

    async def fake_describe(*args, **kwargs):
        describe_calls.append(1)
        return "свежее"

    async def fake_queue(update, context, text, media_description=None, media_kind=None):
        queued.append(media_description)

    monkeypatch.setattr(handlers, "download_media_as_base64", fake_download)
    monkeypatch.setattr(handlers, "describe_images", fake_describe)
    monkeypatch.setattr(handlers, "queue_message", fake_queue)

    u1 = _Update(_Message(media_group_id="mg1", photos=[_PhotoSize("f1", "a")]))
    u2 = _Update(_Message(media_group_id="mg1", photos=[_PhotoSize("f2", "b")]))

    async def run():
        await handlers.handle_media(u1, _Context())
        await handlers.handle_media(u2, _Context())
        await asyncio.sleep(0.2)

    asyncio.run(run())

    assert describe_calls == []
    assert downloads == []
    assert queued == ["из кэша"]


def test_album_policy_block_passed_to_queue(monkeypatch):
    _clear_album_state()
    monkeypatch.setattr(handlers, "VISION_MODE", True)
    monkeypatch.setattr(handlers, "IMAGE_VISION_PROVIDER", "gemini")
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALBUM_GATHER_SECONDS", 0.05)

    queued = []

    async def fake_download(file_id, context, return_bytes=False, **kwargs):
        return (b"x", "image/jpeg")

    async def fake_describe(images, caption=""):
        return vision.POLICY_BLOCKED_IMAGE

    async def fake_queue(update, context, text, media_description=None, media_kind=None):
        queued.append(media_description)

    monkeypatch.setattr(handlers, "download_media_as_base64", fake_download)
    monkeypatch.setattr(handlers, "describe_images", fake_describe)
    monkeypatch.setattr(handlers, "queue_message", fake_queue)

    u1 = _Update(_Message(media_group_id="mg2", photos=[_PhotoSize("f1", "p1")]))
    u2 = _Update(_Message(media_group_id="mg2", photos=[_PhotoSize("f2", "p2")]))

    async def run():
        await handlers.handle_media(u1, _Context())
        await handlers.handle_media(u2, _Context())
        await asyncio.sleep(0.2)

    asyncio.run(run())

    assert queued == [vision.POLICY_BLOCKED_IMAGE]
    # Policy placeholder is cacheable so we do not re-hit Gemini for the same album.
    assert state.get_cached_media_description(album_cache_key(["p1", "p2"]))


def test_native_chat_vision_skips_gemini_and_renders_image_urls(monkeypatch):
    """image_vision_provider='chat' caches image bytes and emits OpenAI image_url blocks."""
    from berangaria.chat.history_rendering import render_history_for_api

    _clear_album_state()
    state.media_image_cache.clear()
    monkeypatch.setattr(handlers, "VISION_MODE", True)
    monkeypatch.setattr(handlers, "IMAGE_VISION_PROVIDER", "chat")
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])
    monkeypatch.setattr(handlers, "ALBUM_GATHER_SECONDS", 0.05)

    gemini_called = []
    queued = []

    async def fake_download(file_id, context, return_bytes=False, **kwargs):
        raw = f"img-{file_id}".encode()
        if return_bytes:
            return raw, "image/jpeg"
        import base64
        return base64.b64encode(raw).decode("utf-8"), "image/jpeg"

    async def boom_gemini(*args, **kwargs):
        gemini_called.append(1)
        raise AssertionError("Gemini must not be called when image_vision_provider='chat'")

    async def fake_queue(
        update, context, text, media_description=None, media_kind=None, media_images=None
    ):
        queued.append({
            "text": text,
            "media_description": media_description,
            "media_images": media_images,
        })

    monkeypatch.setattr(handlers, "download_media_as_base64", fake_download)
    monkeypatch.setattr(handlers, "describe_images", boom_gemini)
    monkeypatch.setattr(handlers, "describe_image_bytes", boom_gemini)
    monkeypatch.setattr(handlers, "queue_message", fake_queue)

    u1 = _Update(_Message(media_group_id="mg-native", photos=[_PhotoSize("f1", "n1")], caption="смотри"))
    u2 = _Update(_Message(media_group_id="mg-native", photos=[_PhotoSize("f2", "n2")]))

    async def run():
        await handlers.handle_media(u1, _Context())
        await handlers.handle_media(u2, _Context())
        await asyncio.sleep(0.2)

    asyncio.run(run())

    assert gemini_called == []
    assert len(queued) == 1
    assert queued[0]["media_images"] == [
        {"id": "n1", "mime": "image/jpeg"},
        {"id": "n2", "mime": "image/jpeg"},
    ]

    history = [
        {
            "role": "user",
            "content": "[User: Tester] [Message: смотри] [Image description: прикреплён альбом из 2 фото]",
            "sid": 1,
            "media_images": queued[0]["media_images"],
        }
    ]
    rendered = render_history_for_api(history, native_images=True)
    assert isinstance(rendered[0]["content"], list)
    assert rendered[0]["content"][0]["type"] == "text"
    assert "[#1]" in rendered[0]["content"][0]["text"]
    assert len(rendered[0]["content"]) == 3
    assert rendered[0]["content"][1]["type"] == "image_url"
    assert rendered[0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # By default (no sliding window), appending later text turns preserves earlier image_url blocks
    # so the committed provider prefix never mutates and KV-cache stays valid.
    for sid in range(2, 8):
        history.append({"role": "user", "content": f"[User: Tester] [Message: ход {sid}]", "sid": sid})
    preserved = render_history_for_api(history, native_images=True)
    assert isinstance(preserved[0]["content"], list)
    assert len(preserved[0]["content"]) == 3

    # Explicit image_window remains supported when passed directly.
    windowed = render_history_for_api(history, native_images=True, image_window=1)
    assert isinstance(windowed[0]["content"], str)


def test_render_history_does_not_retro_inject_images_into_sent_messages():
    from berangaria.chat.history_rendering import render_history_for_api

    state.media_image_cache.clear()
    try:
        # Message already sent to provider when cache was cold (e.g. after restart).
        sent_without_img = {
            "role": "user",
            "content": "[User: Tester] [Message: (сообщение без текста)] [Image description: стикер 🌟]",
            "sid": 1,
            "provider_sent": True,
            "provider_native_images": False,
            "media_images": [{"id": "sticker-1", "mime": "image/webp"}],
        }
        legacy_sent_without_flag = {
            "role": "user",
            "content": "[User: Tester] [Message: (сообщение без текста)] [Image description: стикер 🤪]",
            "sid": 2,
            "provider_sent": True,
            "media_images": [{"id": "sticker-2", "mime": "image/webp"}],
        }
        fresh_with_img = {
            "role": "user",
            "content": "[User: Tester] [Message: (сообщение без текста)] [Image description: стикер 🌟]",
            "sid": 3,
            "provider_sent": False,
            "media_images": [{"id": "sticker-1", "mime": "image/webp"}],
        }

        # Later in the session, the same stickers arrive and repopulate the RAM cache.
        state.cache_media_image("sticker-1", "AAAA", "image/webp")
        state.cache_media_image("sticker-2", "BBBB", "image/webp")

        rendered = render_history_for_api(
            [sent_without_img, legacy_sent_without_flag, fresh_with_img],
            native_images=True,
        )
        assert isinstance(rendered[0]["content"], str)
        assert isinstance(rendered[1]["content"], str)
        assert isinstance(rendered[2]["content"], list)
        assert rendered[2]["content"][1]["type"] == "image_url"
    finally:
        state.media_image_cache.clear()


def test_stickers_use_gemini_and_persistent_cache_while_photos_stay_native(monkeypatch, isolated_db):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from berangaria.chat import media_handlers

    state.media_description_cache.clear()
    state.media_image_cache.clear()
    monkeypatch.setattr(handlers, "VISION_MODE", True)
    monkeypatch.setattr(handlers, "IMAGE_VISION_PROVIDER", "chat")
    monkeypatch.setattr(handlers, "STICKER_VISION_PROVIDER", "gemini")
    monkeypatch.setattr(handlers, "ALLOWED_USERS", [1])

    describe_calls = []
    queued = []

    async def fake_download(file_id, context, return_bytes=False, **kwargs):
        return (b"sticker-bytes", "image/webp") if return_bytes else ("c3RpY2tlcg==", "image/webp")

    async def fake_describe(image_bytes, mime, caption=""):
        describe_calls.append(caption)
        return "смеющийся кот с подписью лол"

    async def fake_queue(
        update, context, text, media_description=None, media_kind=None, media_images=None
    ):
        queued.append({
            "text": text,
            "media_description": media_description,
            "media_kind": media_kind,
            "media_images": media_images,
        })

    monkeypatch.setattr(handlers, "download_media_as_base64", fake_download)
    monkeypatch.setattr(handlers, "describe_image_bytes", fake_describe)
    monkeypatch.setattr(handlers, "queue_message", fake_queue)

    sticker_update = SimpleNamespace(
        message=SimpleNamespace(
            sticker=SimpleNamespace(
                file_id="sf1",
                file_unique_id="stk-persist-1",
                emoji="😂",
                is_animated=False,
                is_video=False,
                file_size=1234,
            ),
            reply_text=AsyncMock(),
        ),
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=1, type="private"),
    )
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    # First time: calls Gemini Flash and stores in SQLite.
    asyncio.run(media_handlers.handle_sticker(sticker_update, context, handlers._media_runtime()))
    assert len(describe_calls) == 1
    assert queued[-1]["media_images"] is None
    assert queued[-1]["media_description"] == "смеющийся кот с подписью лол"

    # Simulate restart by clearing RAM caches; second time must hit SQLite with 0 Gemini calls.
    state.media_description_cache.clear()
    asyncio.run(media_handlers.handle_sticker(sticker_update, context, handlers._media_runtime()))
    assert len(describe_calls) == 1
    assert queued[-1]["media_images"] is None
    assert queued[-1]["media_description"] == "смеющийся кот с подписью лол"

    # Photos still use native chat vision when image_vision_provider == "chat".
    photo_update = SimpleNamespace(
        message=SimpleNamespace(
            photo=[SimpleNamespace(file_id="pf1", file_unique_id="photo-1", file_size=2000)],
            media_group_id=None,
            caption="глянь",
            reply_text=AsyncMock(),
        ),
        effective_user=SimpleNamespace(id=1),
        effective_chat=SimpleNamespace(id=1, type="private"),
    )
    asyncio.run(media_handlers.handle_media(photo_update, context, handlers._media_runtime()))
    assert len(describe_calls) == 1
    assert queued[-1]["media_images"] == [{"id": "photo-1", "mime": "image/webp"}]
