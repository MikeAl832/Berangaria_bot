"""Unit tests for Gemini vision helpers: multi-image and safety blocks."""

import asyncio
import logging

from berangaria.media import vision


def test_gemini_extract_text_prompt_block():
    text, blocked = vision._gemini_extract_text({
        "promptFeedback": {"blockReason": "SAFETY"},
        "candidates": [],
    })
    assert text == ""
    assert blocked is True


def test_gemini_extract_text_finish_reason_safety():
    text, blocked = vision._gemini_extract_text({
        "candidates": [{
            "finishReason": "SAFETY",
            "content": {"parts": []},
        }],
    })
    assert text == ""
    assert blocked is True


def test_gemini_extract_text_ok():
    text, blocked = vision._gemini_extract_text({
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"text": "Кот на столе"}]},
        }],
    })
    assert text == "Кот на столе"
    assert blocked is False


def test_gemini_extract_text_empty_candidates_not_blocked():
    text, blocked = vision._gemini_extract_text({"candidates": []})
    assert text == ""
    assert blocked is False


def test_gemini_extract_text_excludes_thought_parts_and_guards_non_string_text():
    text, blocked = vision._gemini_extract_text({
        "candidates": [{
            "finishReason": "STOP",
            "content": {
                "parts": [
                    {"thought": True, "text": "секретные рассуждения"},
                    {"text": None},
                    {"text": 123},
                    {"inlineData": {"mimeType": "image/png", "data": "abc"}},
                    {"text": "Кот на столе"},
                    {"thought": False, "text": " и кружка"},
                ]
            },
        }],
    })
    assert text == "Кот на столе и кружка"
    assert blocked is False

    # None-only text must not raise TypeError.
    text_none, blocked_none = vision._gemini_extract_text({
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"text": None}]},
        }],
    })
    assert text_none == ""
    assert blocked_none is False

    # Thought-only content must not mask a safety/policy refusal.
    text_thought_block, blocked_thought = vision._gemini_extract_text({
        "candidates": [{
            "finishReason": "PROHIBITED_CONTENT",
            "content": {"parts": [{"thought": True, "text": "не могу описать"}]},
        }],
    })
    assert text_thought_block == ""
    assert blocked_thought is True


def test_gemini_extract_text_all_policy_finish_reasons_are_blocked():
    for reason in (
        "SAFETY",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "RECITATION",
        "prohibited_content",
    ):
        text, blocked = vision._gemini_extract_text({
            "candidates": [{"finishReason": reason}],
        })
        assert text == "", reason
        assert blocked is True, reason

    # Non-policy finish reasons with empty parts are technical/empty failures, not policy blocks.
    for reason in ("STOP", "MAX_TOKENS", "OTHER"):
        text, blocked = vision._gemini_extract_text({
            "candidates": [{"finishReason": reason, "content": {"parts": []}}],
        })
        assert text == "", reason
        assert blocked is False, reason


def test_gemini_extract_text_prompt_feedback_block_reason_edge_cases():
    # Missing candidates key with promptFeedback.blockReason.
    text, blocked = vision._gemini_extract_text({
        "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
    })
    assert text == ""
    assert blocked is True

    # Empty candidate with promptFeedback.blockReason still marks blocked.
    text2, blocked2 = vision._gemini_extract_text({
        "promptFeedback": {"blockReason": "SAFETY"},
        "candidates": [{"content": {"parts": []}}],
    })
    assert text2 == ""
    assert blocked2 is True

    # Unspecified blockReason is not a real refusal.
    text3, blocked3 = vision._gemini_extract_text({
        "promptFeedback": {"blockReason": "BLOCK_REASON_UNSPECIFIED"},
        "candidates": [],
    })
    assert text3 == ""
    assert blocked3 is False


def test_image_prompt_album_mentions_count():
    single = vision._image_prompt(1)
    album = vision._image_prompt(3)
    assert "альбом" not in single.lower()
    assert "3" in album
    assert "альбом" in album.lower()


def test_audio_prompt_hints_configured_spoken_names(monkeypatch):
    monkeypatch.setattr(vision, "BOT_NAMES", ["Бер", "Ber"])

    prompt = vision._audio_prompt()

    assert "«Бер»" in prompt
    assert "«Ber»" in prompt
    assert "только если оно действительно произнесено" in prompt


def test_gemini_audio_400_retries_then_returns_empty_and_removes_temp_file(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(vision, "GEMINI_GENERATE_MAX_ATTEMPTS", 3)
    audio_path = tmp_path / "voice.ogg"
    audio_path.write_bytes(b"not-real-audio")
    posts = {"n": 0}

    class _Resp:
        status_code = 400
        text = "invalid audio payload"

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            posts["n"] += 1
            return _Resp()

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())
    monkeypatch.setattr(vision.asyncio, "sleep", _no_sleep)

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(vision.transcribe_audio(
            audio_path=str(audio_path),
            mime="audio/ogg",
        ))

    assert result == ""
    assert posts["n"] == 3
    assert not audio_path.exists()
    assert "Gemini audio API 400" in caplog.text


def test_gemini_generate_content_retries_400_then_succeeds(monkeypatch):
    posts = {"n": 0}

    class _Resp:
        def __init__(self, status_code, text="ok", payload=None):
            self.status_code = status_code
            self.text = text
            self._payload = payload or {}

        def json(self):
            return self._payload

    class _Client:
        async def post(self, url, json=None, headers=None):
            posts["n"] += 1
            if posts["n"] < 3:
                return _Resp(400, "invalid argument")
            return _Resp(200, "ok", {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(vision.asyncio, "sleep", _no_sleep)
    response = asyncio.run(
        vision._gemini_generate_content(
            _Client(),
            "https://example.test",
            {},
            {},
            label="video",
        )
    )
    assert posts["n"] == 3
    assert response.status_code == 200


def test_describe_images_single_call_with_multiple_parts(monkeypatch):
    """N images must produce one generateContent request with N inline_data parts."""
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")

    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": "два кадра: кот и собака"}]},
                }],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            }

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json
            return _Resp()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    images = [
        (b"img-one", "image/jpeg"),
        (b"img-two", "image/png"),
    ]
    result = asyncio.run(vision.describe_images(images, caption="смотри"))

    assert result == "два кадра: кот и собака"
    parts = captured["json"]["contents"][0]["parts"]
    # 1 text + 2 images
    assert len(parts) == 3
    assert "text" in parts[0]
    assert "альбом" in parts[0]["text"].lower()
    assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[2]["inline_data"]["mime_type"] == "image/png"
    assert captured["json"]["generationConfig"]["maxOutputTokens"] == 4096


def test_describe_images_returns_policy_placeholder_when_blocked(monkeypatch):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")

    class _Resp:
        status_code = 200

        def json(self):
            return {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "candidates": []}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            return _Resp()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    result = asyncio.run(vision.describe_image_bytes(b"x", "image/jpeg"))
    assert result == vision.POLICY_BLOCKED_IMAGE
    assert "NSFW" in result or "чувствительн" in result


class _FakeUploadResponse:
    def __init__(self, status_code=200, *, headers=None, payload=None, text=""):
        self.status_code = status_code
        self.headers = headers or {}
        self._payload = payload
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_gemini_upload_file_uses_upload_endpoint_and_polls_v1beta(monkeypatch, tmp_path):
    """Resumable upload start must hit /upload/v1beta/files while polling stays on /v1beta/..."""
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_MAX_WAIT_SEC", 10)
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_BACKOFF_INITIAL", 1)
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_BACKOFF_MAX", 2)

    media_path = tmp_path / "clip.mp4"
    media_bytes = b"0123456789abcdef"
    media_path.write_bytes(media_bytes)

    upload_session_url = "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=sess-1"
    file_uri = "https://generativelanguage.googleapis.com/v1beta/files/abc123"
    calls = {"post": [], "get": [], "delete": []}
    poll_states = iter(["PROCESSING", "ACTIVE"])

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None, content=None):
            calls["post"].append({"url": url, "headers": headers, "json": json, "content": content})
            if len(calls["post"]) == 1:
                return _FakeUploadResponse(headers={"X-Goog-Upload-URL": upload_session_url})
            return _FakeUploadResponse(
                payload={"file": {"uri": file_uri, "name": "files/abc123"}}
            )

        async def get(self, url, headers=None):
            calls["get"].append({"url": url, "headers": headers})
            return _FakeUploadResponse(payload={"name": "files/abc123", "state": next(poll_states)})

        async def delete(self, url, headers=None):
            calls["delete"].append({"url": url, "headers": headers})
            return _FakeUploadResponse()

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())
    monkeypatch.setattr(vision.asyncio, "sleep", _no_sleep)

    result = asyncio.run(vision._gemini_upload_file(str(media_path), "video/mp4"))

    assert result == file_uri
    assert len(calls["post"]) == 2
    assert calls["post"][0]["url"] == "https://generativelanguage.googleapis.com/upload/v1beta/files"
    assert calls["post"][0]["url"] != "https://generativelanguage.googleapis.com/v1beta/files"
    assert calls["post"][0]["headers"]["X-Goog-Upload-Protocol"] == "resumable"
    assert calls["post"][0]["headers"]["X-Goog-Upload-Command"] == "start"
    assert calls["post"][0]["headers"]["X-Goog-Upload-Header-Content-Length"] == str(len(media_bytes))
    assert calls["post"][0]["headers"]["X-Goog-Upload-Header-Content-Type"] == "video/mp4"
    assert calls["post"][1]["url"] == upload_session_url
    assert calls["post"][1]["content"] == media_bytes
    assert [c["url"] for c in calls["get"]] == [
        "https://generativelanguage.googleapis.com/v1beta/files/abc123",
        "https://generativelanguage.googleapis.com/v1beta/files/abc123",
    ]
    assert calls["delete"] == []


def test_gemini_delete_file_targets_v1beta_api_base(monkeypatch):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    deleted = []

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def delete(self, url, headers=None):
            deleted.append((url, headers))
            return _FakeUploadResponse()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    asyncio.run(
        vision._gemini_delete_file("https://generativelanguage.googleapis.com/v1beta/files/vid42")
    )
    asyncio.run(vision._gemini_delete_file("files/aud99"))

    assert [u for u, _ in deleted] == [
        "https://generativelanguage.googleapis.com/v1beta/files/vid42",
        "https://generativelanguage.googleapis.com/v1beta/files/aud99",
    ]
    assert all("/upload/" not in u for u, _ in deleted)
    assert all(h == {"x-goog-api-key": "test-key"} for _, h in deleted)


def test_gemini_upload_file_missing_name_skips_polling_and_deletes_remote(monkeypatch, tmp_path):
    """Missing file name must never poll /v1beta/None and should clean up the uploaded URI."""
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    media_path = tmp_path / "missing_name.mp4"
    media_path.write_bytes(b"video-bytes")

    calls = {"get": [], "delete": []}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None, content=None):
            if url == f"{vision.GEMINI_UPLOAD_API_BASE}/files":
                return _FakeUploadResponse(headers={"x-goog-upload-url": "https://upload.test/session"})
            return _FakeUploadResponse(
                payload={
                    "file": {
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/orphan1",
                    }
                }
            )

        async def get(self, url, headers=None):
            calls["get"].append(url)
            return _FakeUploadResponse(payload={"state": "ACTIVE"})

        async def delete(self, url, headers=None):
            calls["delete"].append(url)
            return _FakeUploadResponse()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    result = asyncio.run(vision._gemini_upload_file(str(media_path), "video/mp4"))

    assert result is None
    assert calls["get"] == []
    assert calls["delete"] == ["https://generativelanguage.googleapis.com/v1beta/files/orphan1"]


def test_gemini_upload_file_missing_uri_and_name_skips_polling_and_delete(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    media_path = tmp_path / "empty_meta.mp4"
    media_path.write_bytes(b"video-bytes")

    calls = {"get": [], "delete": []}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None, content=None):
            if url == f"{vision.GEMINI_UPLOAD_API_BASE}/files":
                return _FakeUploadResponse(headers={"x-goog-upload-url": "https://upload.test/session"})
            return _FakeUploadResponse(payload={"file": {}})

        async def get(self, url, headers=None):
            calls["get"].append(url)
            return _FakeUploadResponse(payload={"state": "ACTIVE"})

        async def delete(self, url, headers=None):
            calls["delete"].append(url)
            return _FakeUploadResponse()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    result = asyncio.run(vision._gemini_upload_file(str(media_path), "video/mp4"))

    assert result is None
    assert calls["get"] == []
    assert calls["delete"] == []


def test_gemini_upload_file_failed_state_deletes_remote_file(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_MAX_WAIT_SEC", 10)
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_BACKOFF_INITIAL", 1)
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_BACKOFF_MAX", 2)

    media_path = tmp_path / "failed.mp4"
    media_path.write_bytes(b"bad-video")
    calls = {"get": [], "delete": []}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None, content=None):
            if url == f"{vision.GEMINI_UPLOAD_API_BASE}/files":
                return _FakeUploadResponse(headers={"X-Goog-Upload-URL": "https://upload.test/session"})
            return _FakeUploadResponse(
                payload={
                    "file": {
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/fail123",
                        "name": "files/fail123",
                    }
                }
            )

        async def get(self, url, headers=None):
            calls["get"].append(url)
            return _FakeUploadResponse(payload={"name": "files/fail123", "state": "FAILED"})

        async def delete(self, url, headers=None):
            calls["delete"].append(url)
            return _FakeUploadResponse()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    result = asyncio.run(vision._gemini_upload_file(str(media_path), "video/mp4"))

    assert result is None
    assert calls["get"] == ["https://generativelanguage.googleapis.com/v1beta/files/fail123"]
    assert calls["delete"] == ["https://generativelanguage.googleapis.com/v1beta/files/fail123"]


def test_gemini_upload_file_timeout_deletes_remote_file(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_MAX_WAIT_SEC", 3)
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_BACKOFF_INITIAL", 2)
    monkeypatch.setattr(vision, "GEMINI_UPLOAD_BACKOFF_MAX", 2)

    media_path = tmp_path / "slow.mp4"
    media_path.write_bytes(b"slow-video")
    calls = {"get": [], "delete": []}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None, content=None):
            if url == f"{vision.GEMINI_UPLOAD_API_BASE}/files":
                return _FakeUploadResponse(headers={"X-Goog-Upload-URL": "https://upload.test/session"})
            return _FakeUploadResponse(
                payload={
                    "file": {
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/slow123",
                        "name": "files/slow123",
                    }
                }
            )

        async def get(self, url, headers=None):
            calls["get"].append(url)
            return _FakeUploadResponse(payload={"name": "files/slow123", "state": "PROCESSING"})

        async def delete(self, url, headers=None):
            calls["delete"].append(url)
            return _FakeUploadResponse()

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())
    monkeypatch.setattr(vision.asyncio, "sleep", _no_sleep)

    result = asyncio.run(vision._gemini_upload_file(str(media_path), "video/mp4"))

    assert result is None
    assert len(calls["get"]) == 2
    assert all(u == "https://generativelanguage.googleapis.com/v1beta/files/slow123" for u in calls["get"])
    assert calls["delete"] == ["https://generativelanguage.googleapis.com/v1beta/files/slow123"]


def test_large_video_and_audio_cleanup_tracks_background_tasks(monkeypatch, tmp_path):
    """Fire-and-forget delete tasks for uploaded video/audio stay referenced until done."""
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(vision, "GEMINI_INLINE_MAX_BYTES", 4)

    video_path = tmp_path / "big.mp4"
    video_path.write_bytes(b"12345678")
    audio_path = tmp_path / "big.ogg"
    audio_path.write_bytes(b"12345678")

    deleted_urls = []
    gate = asyncio.Event()

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            return _FakeUploadResponse(
                payload={
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
                }
            )

        async def delete(self, url, headers=None):
            await gate.wait()
            deleted_urls.append(url)
            return _FakeUploadResponse()

    async def _fake_upload(file_path, mime):
        suffix = "vid1" if mime.startswith("video/") else "aud1"
        return f"https://generativelanguage.googleapis.com/v1beta/files/{suffix}"

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())
    monkeypatch.setattr(vision, "_gemini_upload_file", _fake_upload)

    async def _run():
        gate.clear()
        assert len(vision._BACKGROUND_TASKS) == 0

        vid_res = await vision._gemini_describe_video(str(video_path), "video/mp4", "", 5.0)
        aud_res = await vision._gemini_transcribe_audio(str(audio_path), "audio/ogg")
        assert vid_res == "ok"
        assert aud_res == "ok"

        # Both delete tasks must be strongly referenced while awaiting the gate.
        assert len(vision._BACKGROUND_TASKS) == 2
        pending = list(vision._BACKGROUND_TASKS)

        gate.set()
        await asyncio.gather(*pending)
        # Yield once so done callbacks discard completed tasks.
        await asyncio.sleep(0)
        assert len(vision._BACKGROUND_TASKS) == 0

    asyncio.run(_run())

    assert sorted(deleted_urls) == [
        "https://generativelanguage.googleapis.com/v1beta/files/aud1",
        "https://generativelanguage.googleapis.com/v1beta/files/vid1",
    ]


def test_gemini_generate_content_clamps_non_positive_max_attempts(monkeypatch):
    monkeypatch.setattr(vision, "GEMINI_GENERATE_MAX_ATTEMPTS", 0)
    posts = {"n": 0}

    class _Resp:
        status_code = 500
        text = "boom"

    class _Client:
        async def post(self, url, json=None, headers=None):
            posts["n"] += 1
            return _Resp()

    response = asyncio.run(
        vision._gemini_generate_content(
            _Client(),
            "https://example.test",
            {},
            {},
            label="image",
        )
    )

    assert posts["n"] == 1
    assert response.status_code == 500


def test_is_uncacheable_media_description_and_no_unused_audio_constant():
    assert not hasattr(vision, "VISION_FAILED_AUDIO")
    assert vision.is_uncacheable_media_description(None)
    assert vision.is_uncacheable_media_description("")
    assert vision.is_uncacheable_media_description(vision.VISION_FAILED_IMAGE)
    assert vision.is_uncacheable_media_description(vision.VISION_FAILED_VIDEO)
    assert vision.is_uncacheable_media_description(vision.VISION_FAILED_DOCUMENT)
    assert vision.is_uncacheable_media_description(vision.VISION_FAILED_DOWNLOAD_VIDEO)
    assert vision.is_uncacheable_media_description(vision.VISION_FAILED_DOWNLOAD_STICKER)
    assert vision.is_uncacheable_media_description(vision.VISION_FAILED_DOWNLOAD_DOCUMENT)
    assert vision.is_uncacheable_media_description("(не удалось загрузить)")
    assert not vision.is_uncacheable_media_description("Кот сидит на окне")
    assert not vision.is_uncacheable_media_description(vision.POLICY_BLOCKED_DOCUMENT)


def test_video_prompt_variants_for_video_note_and_animation(monkeypatch):
    monkeypatch.setattr(vision, "BOT_NAMES", ["Бер", "Берангария"])

    default_prompt = vision._video_prompt(12.0)
    note_prompt = vision._video_prompt(8.0, media_kind="video_note")
    anim_prompt = vision._video_prompt(3.0, media_kind="animation")

    assert "Это видео длиной 12 секунд" in default_prompt
    assert "речь/звуки/музыку" in default_prompt

    assert "кружочек" in note_prompt.lower()
    assert "дословно транскрибируй" in note_prompt.lower()
    assert "«Бер»" in note_prompt
    assert "«Берангария»" in note_prompt
    assert "1 короткое предложение" in note_prompt

    assert "gif" in anim_prompt.lower()
    assert "речь" not in anim_prompt.lower()
    assert "музык" not in anim_prompt.lower()


def test_describe_video_forwards_media_kind_and_removes_temp_file(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(vision, "BOT_NAMES", ["Бер"])

    video_path = tmp_path / "circle.mp4"
    video_path.write_bytes(b"fake-circle-bytes")
    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": "Бер, привет! (парень идёт по улице)"}]},
                }],
            }

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            captured["prompt"] = json["contents"][0]["parts"][0]["text"]
            return _Resp()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    result = asyncio.run(
        vision.describe_video(
            video_path=str(video_path),
            mime="video/mp4",
            duration=7.0,
            media_kind="video_note",
        )
    )

    assert result == "Бер, привет! (парень идёт по улице)"
    assert "кружочек" in captured["prompt"].lower()
    assert "«Бер»" in captured["prompt"]
    assert not video_path.exists()


def test_vision_uses_shared_http_pool_when_httpx_not_patched(monkeypatch):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")

    pool_calls = []
    post_calls = []

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": "пул сработал"}]},
                }],
            }

    class _PooledClient:
        async def post(self, url, json=None, headers=None, timeout=None):
            post_calls.append({"url": url, "timeout": timeout})
            return _Resp()

    pooled = _PooledClient()

    def _fake_get_async_client(name="default", **kwargs):
        pool_calls.append(name)
        return pooled

    monkeypatch.setattr(vision.http_pool, "is_async_client_patched", lambda _m=None: False)
    monkeypatch.setattr(vision.http_pool, "get_async_client", _fake_get_async_client)

    result = asyncio.run(vision.describe_image_bytes(b"img", "image/jpeg"))

    assert result == "пул сработал"
    assert pool_calls == ["gemini"]
    assert len(post_calls) == 1
    assert post_calls[0]["timeout"] == 180.0


def test_describe_document_inline_and_preserves_local_file(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")

    pdf_path = tmp_path / "contract.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nfake-pdf-body")
    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": "Договор аренды на 12 месяцев."}]},
                }],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12},
            }

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json
            return _Resp()

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    result = asyncio.run(
        vision.describe_document(str(pdf_path), mime_type="application/pdf", filename="contract.pdf")
    )

    assert result == "Договор аренды на 12 месяцев."
    parts = captured["json"]["contents"][0]["parts"]
    assert "contract.pdf" in parts[0]["text"]
    assert parts[1]["inline_data"]["mime_type"] == "application/pdf"
    # Caller retains ownership of local file.
    assert pdf_path.exists()


def test_describe_document_large_uploads_and_schedules_remote_delete(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(vision, "GEMINI_INLINE_MAX_BYTES", 4)

    pdf_path = tmp_path / "large.pdf"
    pdf_path.write_bytes(b"%PDF-1.4-large-payload")
    deleted_urls = []
    captured_parts = []

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            captured_parts.append(json["contents"][0]["parts"])
            return _FakeUploadResponse(
                payload={
                    "candidates": [{
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "Большой отчёт Q4."}]},
                    }],
                }
            )

        async def delete(self, url, headers=None):
            deleted_urls.append(url)
            return _FakeUploadResponse()

    async def _fake_upload(file_path, mime):
        assert mime == "application/pdf"
        return "https://generativelanguage.googleapis.com/v1beta/files/pdf99"

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())
    monkeypatch.setattr(vision, "_gemini_upload_file", _fake_upload)

    async def _run():
        res = await vision.describe_document(str(pdf_path), filename="large.pdf")
        pending = list(vision._BACKGROUND_TASKS)
        if pending:
            await asyncio.gather(*pending)
            await asyncio.sleep(0)
        return res

    result = asyncio.run(_run())

    assert result == "Большой отчёт Q4."
    assert captured_parts[0][1] == {
        "file_data": {
            "mime_type": "application/pdf",
            "file_uri": "https://generativelanguage.googleapis.com/v1beta/files/pdf99",
        }
    }
    assert deleted_urls == ["https://generativelanguage.googleapis.com/v1beta/files/pdf99"]


def test_describe_document_policy_block_and_failure_cases(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-test")

    pdf_path = tmp_path / "blocked.pdf"
    pdf_path.write_bytes(b"%PDF-1.4-data")

    class _BlockedClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            return _FakeUploadResponse(
                payload={"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}
            )

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _BlockedClient())
    assert asyncio.run(vision.describe_document(str(pdf_path))) == vision.POLICY_BLOCKED_DOCUMENT

    # Missing file and oversized file return "".
    assert asyncio.run(vision.describe_document(str(tmp_path / "missing.pdf"))) == ""
    monkeypatch.setattr(vision, "GEMINI_DOCUMENT_MAX_BYTES", 4)
    assert asyncio.run(vision.describe_document(str(pdf_path))) == ""


def test_caption_sticker_for_index_parses_v3_json_and_fenced_output(monkeypatch):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-3.5-flash-lite")

    captured = {}
    fenced_payload = (
        "```json\n"
        '{"emotion": "ирония", "secondary_emotions": ["скепсис", "ухмылка", "скепсис"], '
        '"action": "прищурился и улыбается", '
        '"use_cases": ["ну да конечно", "сарказм"], '
        '"situation": "Когда собеседник несёт сомнительный тейк.", '
        '"keywords": "кот, ухмылка, сарказм", '
        '"character": "null", "franchise": "meme", '
        '"text_on_sticker": "да ладно", '
        '"description": "Рыжий кот скептически прищурился с подписью."}\n'
        "```"
    )

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json
            return _FakeUploadResponse(
                payload={
                    "candidates": [{
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": fenced_payload}]},
                    }],
                }
            )

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())

    record = asyncio.run(
        vision.caption_sticker_for_index(
            b"webp-bytes",
            mime_type="image/webp",
            emoji="😏",
            set_name="funny_cats",
        )
    )

    assert "gemini-3.5-flash-lite:generateContent" in captured["url"]
    assert captured["json"]["generationConfig"]["responseMimeType"] == "application/json"
    assert "temperature" not in captured["json"]["generationConfig"]
    assert record == {
        "emotion": "ирония",
        "secondary_emotions": ["скепсис", "ухмылка"],
        "action": "прищурился и улыбается",
        "use_cases": ["ну да конечно", "сарказм"],
        "situation": "Когда собеседник несёт сомнительный тейк.",
        "keywords": ["кот", "ухмылка", "сарказм"],
        "character": "",
        "franchise": "meme",
        "text_on_sticker": "да ладно",
        "description": "Рыжий кот скептически прищурился с подписью.",
    }


def test_caption_sticker_for_index_handles_invalid_json_block_and_errors(monkeypatch):
    monkeypatch.setattr(vision, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vision, "GEMINI_MODEL", "gemini-3.5-flash-lite")

    responses = iter([
        _FakeUploadResponse(
            payload={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "not json"}]}}]}
        ),
        _FakeUploadResponse(
            payload={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "{}"}]}}]}
        ),
        _FakeUploadResponse(
            payload={"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}
        ),
        _FakeUploadResponse(status_code=500, text="server error"),
    ])

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, headers=None):
            return next(responses)

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **kwargs: _Client())
    monkeypatch.setattr(vision.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(vision, "GEMINI_GENERATE_MAX_ATTEMPTS", 1)

    assert asyncio.run(vision.caption_sticker_for_index(b"x")) is None
    assert asyncio.run(vision.caption_sticker_for_index(b"x")) is None
    assert asyncio.run(vision.caption_sticker_for_index(b"x")) is None
    assert asyncio.run(vision.caption_sticker_for_index(b"x")) is None
    assert asyncio.run(vision.caption_sticker_for_index(b"")) is None
