import asyncio
import base64
import logging
import os
import re
from pathlib import Path

import httpx

from berangaria.config import (
    BOT_NAMES,
    FULL_DEBUG_LOGS,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_UPLOAD_BACKOFF_INITIAL,
    GEMINI_UPLOAD_BACKOFF_MAX,
    GEMINI_UPLOAD_MAX_WAIT_SEC,
)

logger = logging.getLogger(__name__)


def _log_description(prefix: str, description: str, meta: str = "") -> None:
    """
    Logs vision model results.
    FULL_DEBUG_LOGS=True  → full description text.
    FULL_DEBUG_LOGS=False → metadata only (model, tokens, length).
    """
    head = f"{prefix} {meta}".rstrip()
    # Обрезаем длинные описания для INFO режима (80 символов), в DEBUG будет полное
    short_desc = description[:80] + "..." if len(description) > 80 else description
    logger.info(f"{head} | {len(description)} chars | {short_desc}")
    
    if FULL_DEBUG_LOGS:
        logger.debug(f"Полное описание:\n{description}")


# ========================== PROMPTS ==========================

# Distinct from a technical failure so the chat LLM can react without inventing
# visual details. Used when Gemini returns promptFeedback.blockReason / SAFETY.
POLICY_BLOCKED_IMAGE = (
    "(модель зрения отказалась описывать изображение из‑за ограничений безопасности; "
    "содержимое, вероятно, чувствительное или NSFW — не выдумывай детали кадра)"
)
POLICY_BLOCKED_VIDEO = (
    "(модель зрения отказалась описывать видео из‑за ограничений безопасности; "
    "содержимое, вероятно, чувствительное или NSFW — не выдумывай детали)"
)
POLICY_BLOCKED_AUDIO = (
    "(модель зрения отказалась разбирать аудио из‑за ограничений безопасности; "
    "содержимое, вероятно, чувствительное — не выдумывай, что было сказано)"
)
VISION_FAILED_IMAGE = (
    "(технический сбой: изображение получено, но описание не удалось; "
    "не выдумывай содержимое; если пользователь настаивает — попроси скинуть ещё раз)"
)
VISION_FAILED_VIDEO = (
    "(технический сбой: видео получено, но описание не удалось; "
    "не выдумывай содержимое; если пользователь настаивает на описании — "
    "попроси скинуть это видео ещё раз)"
)
VISION_FAILED_DOWNLOAD_VIDEO = "(не удалось скачать видео)"
VISION_FAILED_DOWNLOAD_STICKER = "(не удалось скачать стикер)"


def is_uncacheable_media_description(text: str | None) -> bool:
    """True for technical/download failures that must not be cached as success."""
    if not text:
        return True
    if text in {
        VISION_FAILED_IMAGE,
        VISION_FAILED_VIDEO,
        VISION_FAILED_DOWNLOAD_VIDEO,
        VISION_FAILED_DOWNLOAD_STICKER,
    }:
        return True
    # Legacy short placeholders still present in older caches / hot patches.
    return text.startswith("(не удалось")


_IMAGE_PROMPT_CORE = (
    "Перечисли конкретные факты на русском языке:\n"
    "- Кто и что в кадре, что делают, выражение лиц и важные мелкие детали\n"
    "- Весь видимый текст, подписи, цифры и интерфейс: процитируй дословно\n"
    "- Узнаваемые люди, персонажи, бренды, игры, фильмы и шаблоны мемов: назови прямо "
    "(если это мем, укажи, на каком контрасте или каламбуре построена шутка; "
    "если не уверен в опознании, напиши \"похоже на...\")\n\n"
    "Пиши сжато, обычным связным текстом без заголовков, списков, воды про цветовую гамму "
    "и собственных шуток. Не начинай со слов \"На картинке\" или \"Изображение показывает\"."
)


_STICKER_PROMPT = (
    "Кратко опиши этот стикер из Telegram одним-двумя короткими предложениями на русском языке "
    "(желательно до 220 символов) для собеседника в текстовом чате:\n"
    "- Кто или что изображено (если узнаваемый персонаж или мем — назови), поза и эмоция\n"
    "- Видимый текст или надпись на стикере процитируй дословно\n"
    "Пиши сжато, без воды про фон, цвета и без своих шуток. Не начинай со слов «На стикере» или «Изображение показывает»."
)


def _image_prompt(image_count: int = 1) -> str:
    """Vision prompt for one photo or a multi-image album (single Gemini call)."""
    if image_count <= 1:
        intro = (
            "Точно зафиксируй содержимое изображения для собеседника в текстовом чате, "
            "который сам файл не видит."
        )
    else:
        intro = (
            f"Это альбом из {image_count} изображений в одном сообщении (кадры идут по порядку). "
            "Зафиксируй их общее содержимое и связь между кадрами (или кратко что на каком, "
            "если они разные), без отдельных заголовков вроде \"Фото 1\"."
        )
    return f"{intro}\n\n{_IMAGE_PROMPT_CORE}"


def _video_prompt(duration: float) -> str:
    intro = "Это видео"
    if duration > 0:
        intro += f" длиной {duration:.0f} секунд"
    intro += ". Точно зафиксируй происходящее для собеседника в текстовом чате."

    return (
        f"{intro}\n\n"
        "Перечисли конкретные факты на русском языке:\n"
        "- Кто и что в кадре, что происходит от начала к концовке\n"
        "- Весь текст на экране и произнесённую речь/звуки/музыку (надписи и ключевые реплики дословно)\n"
        "- Узнаваемые персонажи, мемы, бренды, игры, фильмы (если не уверен, пиши \"похоже на...\")\n\n"
        "Пиши сжато, обычным связным текстом без заголовков, воды про атмосферу и собственных шуток. "
        "Не начинай со слов \"На видео\" или \"В кадрах\"."
    )

# ========================== GEMINI API ==========================

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_UPLOAD_API_BASE = "https://generativelanguage.googleapis.com/upload/v1beta"
GEMINI_INLINE_MAX_BYTES = 18 * 1024 * 1024  # ~18MB inline limit with buffer
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()


GEMINI_GENERATE_MAX_ATTEMPTS = 3
GEMINI_GENERATE_RETRY_STATUSES = frozenset({400, 408, 429, 500, 502, 503, 504})


async def _gemini_generate_content(client, url, payload, headers, *, label: str):
    """POST generateContent with a short retry budget for flaky Gemini errors.

    Includes HTTP 400: some INVALID_ARGUMENT responses are transient around
    media readiness; permanent bad payloads still fail after the last attempt.
    """
    max_attempts = max(1, GEMINI_GENERATE_MAX_ATTEMPTS)
    for attempt in range(1, max_attempts + 1):
        response = await client.post(url, json=payload, headers=headers)
        if response.status_code == 200:
            return response
        body = response.text[:300]
        will_retry = (
            response.status_code in GEMINI_GENERATE_RETRY_STATUSES
            and attempt < max_attempts
        )
        if will_retry:
            delay = min(8.0, float(2 ** (attempt - 1)))
            logger.warning(
                "Gemini %s API %s (attempt %s/%s), retry in %gs: %s",
                label,
                response.status_code,
                attempt,
                max_attempts,
                delay,
                body,
            )
            await asyncio.sleep(delay)
            continue
        logger.error(
            "Gemini %s API %s (attempt %s/%s): %s",
            label,
            response.status_code,
            attempt,
            max_attempts,
            body,
        )
        return response



_GEMINI_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "RECITATION",
})


def _gemini_extract_text(resp_json: dict) -> tuple[str, bool]:
    """Extract text from Gemini response.

    Returns ``(text, blocked)``. ``blocked=True`` means safety/policy refusal
    (promptFeedback.blockReason or a policy/safety finishReason with no usable
    text) — not a transport or empty-model failure.
    """
    if not isinstance(resp_json, dict):
        return "", False

    feedback = resp_json.get("promptFeedback")
    raw_block_reason = (
        feedback.get("blockReason") if isinstance(feedback, dict) else None
    )
    block_reason = ""
    if isinstance(raw_block_reason, str):
        cleaned = raw_block_reason.strip()
        if cleaned and cleaned.upper() != "BLOCK_REASON_UNSPECIFIED":
            block_reason = cleaned

    candidates = resp_json.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        if block_reason:
            logger.warning("Gemini blocked request: %s", block_reason)
            return "", True
        return "", False

    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    text_parts: list[str] = []
    if isinstance(parts, list):
        for p in parts:
            if not isinstance(p, dict) or p.get("thought"):
                continue
            part_text = p.get("text")
            if isinstance(part_text, str):
                text_parts.append(part_text)
    text = "".join(text_parts).strip()
    finish_reason = str(candidate.get("finishReason") or "").upper()
    if finish_reason in _GEMINI_BLOCKED_FINISH_REASONS and not text:
        logger.warning("Gemini blocked response: finishReason=%s", finish_reason)
        return "", True
    if block_reason and not text:
        logger.warning("Gemini blocked request: %s", block_reason)
        return "", True
    return text, False


async def _gemini_describe_images(
    images: list[tuple[bytes, str]],
    caption: str = "",
) -> str:
    """Describe one or more images in a single Gemini generateContent call."""
    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY not set in .env")
        return ""
    if not images:
        return ""

    is_sticker = len(images) == 1 and caption.startswith("Это стикер из Telegram")
    if is_sticker:
        user_text = f"{_STICKER_PROMPT}\n\nКонтекст: {caption}"
        max_tokens = 256
    else:
        user_text = _image_prompt(len(images))
        if caption:
            label = "к альбому" if len(images) > 1 else "к картинке"
            user_text += (
                f"\n\nПользователь добавил подпись {label}: «{caption}»\n"
                "Учитывай её при описании — проверь, совпадает ли подпись с тем, что видишь, "
                "и используй как подсказку для узнавания персонажей."
            )
        # Larger album → allow a longer single answer; still one API call.
        max_tokens = 4096 if len(images) > 1 else 2048

    parts: list[dict] = [{"text": user_text}]
    for image_bytes, mime in images:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        parts.append({"inline_data": {"mime_type": mime, "data": b64}})

    payload = {
        "contents": [{
            "role": "user",
            "parts": parts,
        }],
        # temperature/topP are deliberately omitted: Gemini 3.x is tuned for the
        # default temperature of 1.0, and lower values are documented to cause
        # looping and degraded output. Restraint comes from the prompt text.
        "generationConfig": {
            "maxOutputTokens": max_tokens,
        },
    }

    url = f"{GEMINI_API_BASE}/models/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            r = await _gemini_generate_content(
                client, url, payload, headers, label="image"
            )
            if r.status_code != 200:
                return ""
            data = r.json()
            description, blocked = _gemini_extract_text(data)
            if blocked:
                _log_description(
                    f"🖼️ [Gemini:{GEMINI_MODEL}]",
                    POLICY_BLOCKED_IMAGE,
                    meta=f"blocked images={len(images)}",
                )
                return POLICY_BLOCKED_IMAGE

            usage = data.get("usageMetadata") or {}
            meta = (
                f"tokens prompt={usage.get('promptTokenCount', '?')}, "
                f"out={usage.get('candidatesTokenCount', '?')}, "
                f"images={len(images)}"
            )
            _log_description(f"🖼️ [Gemini:{GEMINI_MODEL}]", description, meta=meta)
            return description
    except Exception as e:
        logger.error(f"Gemini image error: {e}")
        return ""


async def _gemini_upload_file(file_path: str, mime: str) -> str | None:
    """
    Заливает файл в Gemini Files API через resumable upload.
    Возвращает file_uri вида files/abc123 или None при ошибке.
    """
    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY not set in .env")
        return None
    
    if not os.path.exists(file_path):
        logger.error(f"File not found for upload: {file_path}")
        return None

    file_size = os.path.getsize(file_path)
    file_name = os.path.basename(file_path)

    # 1) Старт сессии загрузки
    start_url = f"{GEMINI_UPLOAD_API_BASE}/files"
    start_headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(file_size),
        "X-Goog-Upload-Header-Content-Type": mime,
        "Content-Type": "application/json",
    }
    start_body = {"file": {"display_name": file_name}}

    async with httpx.AsyncClient(timeout=600.0) as client:
        try:
            r = await client.post(start_url, headers=start_headers, json=start_body)
            r.raise_for_status()
            upload_url = r.headers.get("X-Goog-Upload-URL") or r.headers.get("x-goog-upload-url")
            if not upload_url:
                logger.error("Gemini upload: нет upload URL в ответе")
                return None
        except Exception as e:
            logger.error(f"Gemini upload start: {e}")
            return None

        # 2) Загрузка содержимого
        delete_target = ""
        keep_remote_file = False
        try:
            file_bytes = await asyncio.to_thread(Path(file_path).read_bytes)
            up_headers = {
                "Content-Length": str(file_size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            }
            r2 = await client.post(upload_url, headers=up_headers, content=file_bytes)
            r2.raise_for_status()
            data = r2.json()
            file_info = data.get("file") if isinstance(data, dict) else None
            if not isinstance(file_info, dict):
                file_info = {}
            raw_uri = file_info.get("uri")
            raw_name = file_info.get("name")
            file_uri = raw_uri.strip() if isinstance(raw_uri, str) else ""
            file_name_id = (
                raw_name.strip().lstrip("/") if isinstance(raw_name, str) else ""
            )
            delete_target = (
                file_uri
                if re.search(r"files/[^/?#]+", file_uri)
                else file_name_id
            )
            if not file_uri or not file_name_id:
                logger.error(
                    f"Gemini upload finalize: нет uri или name в ответе: {data}"
                )
                return None
            logger.info(f"📤 Gemini Files: загружено {file_name_id} ({file_size} байт)")

            # 3) Дождаться, пока файл станет ACTIVE (для видео идёт препроцессинг)
            poll_url = f"{GEMINI_API_BASE}/{file_name_id}"
            max_wait_time = GEMINI_UPLOAD_MAX_WAIT_SEC
            wait_time = 0
            backoff = GEMINI_UPLOAD_BACKOFF_INITIAL
            
            while wait_time < max_wait_time:
                pr = await client.get(poll_url, headers={"x-goog-api-key": GEMINI_API_KEY})
                if pr.status_code != 200:
                    logger.warning(f"Gemini poll {pr.status_code}: {pr.text[:200]}")
                    await asyncio.sleep(backoff)
                    wait_time += backoff
                    backoff = min(backoff * 1.5, GEMINI_UPLOAD_BACKOFF_MAX)
                    continue
                
                poll_data = pr.json()
                state = poll_data.get("state", "")
                if state == "ACTIVE":
                    keep_remote_file = True
                    return file_uri
                if state == "FAILED":
                    logger.error(f"Gemini обработка файла FAILED: {poll_data}")
                    return None
                
                await asyncio.sleep(backoff)
                wait_time += backoff
                backoff = min(backoff * 1.5, GEMINI_UPLOAD_BACKOFF_MAX)

            logger.error(f"Gemini upload: файл не стал ACTIVE за {max_wait_time} сек")
            return None
        except Exception as e:
            logger.error(f"Gemini upload finalize: {e}")
            return None
        finally:
            if delete_target and not keep_remote_file:
                await _gemini_delete_file(delete_target)


async def _gemini_delete_file(file_uri: str) -> None:
    """Best-effort удаление файла из Gemini Files API."""
    if not file_uri:
        return
    # file_uri имеет вид https://...../v1beta/files/abc — берём только files/abc
    name_match = re.search(r"(files/[^/?#]+)", file_uri)
    if not name_match:
        return
    name = name_match.group(1)
    url = f"{GEMINI_API_BASE}/{name}"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            await client.delete(url, headers={"x-goog-api-key": GEMINI_API_KEY})
    except Exception as e:
        logger.debug(f"Gemini delete file ignored: {e}")


def _schedule_gemini_delete_file(file_uri: str) -> asyncio.Task[None]:
    """Schedule best-effort deletion while holding a strong task reference."""
    task = asyncio.create_task(_gemini_delete_file(file_uri))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


async def _gemini_describe_video(video_path: str, mime: str, caption: str, duration: float) -> str:
    """Описывает видео через Gemini API. Не удаляет файл - это ответственность вызывающего кода."""
    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY не задан в .env")
        return ""

    if not os.path.exists(video_path):
        logger.error(f"Файл видео не найден: {video_path}")
        return ""

    file_size = os.path.getsize(video_path)
    user_text = _video_prompt(duration)
    if caption:
        user_text += (
            f"\n\nПользователь добавил подпись к видео: «{caption}»\n"
            "Учитывай её при описании — используй как подсказку для узнавания и контекста."
        )

    file_uri: str | None = None

    # Маленькие видео можно слать inline; крупные — через Files API
    if file_size <= GEMINI_INLINE_MAX_BYTES:
        video_bytes = await asyncio.to_thread(Path(video_path).read_bytes)
        b64 = base64.b64encode(video_bytes).decode("utf-8")
        parts = [
            {"text": user_text},
            {"inline_data": {"mime_type": mime, "data": b64}},
        ]
    else:
        file_uri = await _gemini_upload_file(video_path, mime)
        if not file_uri:
            return ""
        parts = [
            {"text": user_text},
            {"file_data": {"mime_type": mime, "file_uri": file_uri}},
        ]

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        # See the comment in describe_image_bytes: on Gemini 3.x a lowered
        # temperature risks looping.
        "generationConfig": {
            "maxOutputTokens": 4096,
        },
    }

    url = f"{GEMINI_API_BASE}/models/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            r = await _gemini_generate_content(
                client, url, payload, headers, label="video"
            )
            if r.status_code != 200:
                return ""
            data = r.json()
            description, blocked = _gemini_extract_text(data)
            if blocked:
                _log_description(
                    f"🎬 [Gemini:{GEMINI_MODEL}, {file_size} байт]",
                    POLICY_BLOCKED_VIDEO,
                    meta="blocked",
                )
                return POLICY_BLOCKED_VIDEO
            usage = data.get("usageMetadata") or {}
            _log_description(
                f"🎬 [Gemini:{GEMINI_MODEL}, {file_size} байт]",
                description,
                meta=(
                    f"tokens prompt={usage.get('promptTokenCount', '?')}, "
                    f"out={usage.get('candidatesTokenCount', '?')}"
                ),
            )
            return description
    except Exception as e:
        logger.error(f"Gemini video error: {e}")
        return ""
    finally:
        # Подчищаем за собой загруженный файл из Gemini Files API
        if file_uri:
            _schedule_gemini_delete_file(file_uri)


_AUDIO_PROMPT = (
    "Это голосовое или аудио сообщение из чата. "
    "Транскрибируй РЕЧЬ дословно на языке оригинала — так, как человек это сказал.\n\n"
    
    "Верни ТОЛЬКО текст сказанного:\n"
    "- Без комментариев, без кавычек, без префиксов «Человек сказал:»\n"
    "- Если речи нет (музыка, шум, тишина) — кратко опиши, что слышно, в скобках\n"
    "- Мат, сленг, оговорки — всё как есть, дословно\n"
)


def _audio_prompt() -> str:
    """Return the transcription prompt with trusted configured bot-name hints."""
    names = [str(name).strip() for name in BOT_NAMES if str(name).strip()]
    if not names:
        return _AUDIO_PROMPT
    rendered_names = ", ".join(f"«{name}»" for name in names)
    return (
        f"{_AUDIO_PROMPT}"
        f"- Возможные обращения по имени: {rendered_names}. Передавай такое имя "
        "точно, но только если оно действительно произнесено\n"
    )


async def _gemini_transcribe_audio(audio_path: str, mime: str, caption: str = "") -> str:
    """Транскрибирует аудио через Gemini. Файл НЕ удаляет — это делает вызывающий код."""
    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY не задан в .env")
        return ""

    if not os.path.exists(audio_path):
        logger.error(f"Аудиофайл не найден: {audio_path}")
        return ""

    file_size = os.path.getsize(audio_path)
    user_text = _audio_prompt()
    if caption:
        user_text += f"\n\nПользователь добавил подпись: «{caption}»"

    file_uri: str | None = None

    # Маленькие файлы — inline, крупные — через Files API
    if file_size <= GEMINI_INLINE_MAX_BYTES:
        audio_bytes = await asyncio.to_thread(Path(audio_path).read_bytes)
        b64 = base64.b64encode(audio_bytes).decode("utf-8")
        parts = [
            {"text": user_text},
            {"inline_data": {"mime_type": mime, "data": b64}},
        ]
    else:
        file_uri = await _gemini_upload_file(audio_path, mime)
        if not file_uri:
            return ""
        parts = [
            {"text": user_text},
            {"file_data": {"mime_type": mime, "file_uri": file_uri}},
        ]

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        # See the comment in describe_image_bytes: on Gemini 3.x a lowered
        # temperature risks looping.
        "generationConfig": {
            "maxOutputTokens": 2048,
        },
    }

    url = f"{GEMINI_API_BASE}/models/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            r = await _gemini_generate_content(
                client, url, payload, headers, label="audio"
            )
            if r.status_code != 200:
                return ""
            data = r.json()
            transcript, blocked = _gemini_extract_text(data)
            if blocked:
                _log_description(
                    f"🎤 [Gemini:{GEMINI_MODEL}, {file_size} байт]",
                    POLICY_BLOCKED_AUDIO,
                )
                return POLICY_BLOCKED_AUDIO
            _log_description(f"🎤 [Gemini:{GEMINI_MODEL}, {file_size} байт]", transcript)
            return transcript
    except Exception as e:
        logger.error(f"Gemini audio error: {e}")
        return ""
    finally:
        if file_uri:
            _schedule_gemini_delete_file(file_uri)


# ========================== ПУБЛИЧНЫЙ API ==========================

async def describe_image_bytes(image_bytes: bytes, mime: str, caption: str = "") -> str:
    """Возвращает текстовое описание одной картинки через Gemini."""
    return await _gemini_describe_images([(image_bytes, mime)], caption=caption)


async def describe_images(
    images: list[tuple[bytes, str]],
    caption: str = "",
) -> str:
    """Одно описание для одного или нескольких изображений (один вызов Gemini).

    ``images`` — список ``(bytes, mime_type)`` в порядке альбома.
    """
    return await _gemini_describe_images(images, caption=caption)


async def describe_video(
    *,
    video_path: str,
    mime: str = "video/mp4",
    caption: str = "",
    duration: float = 0.0,
) -> str:
    """
    Возвращает текстовое описание видео через Gemini (видео передаётся целиком).
    
    ВАЖНО: Удаление временного файла происходит в finally блоке этой функции.
    """
    if not video_path:
        logger.error("video_path обязателен")
        return ""
    
    try:
        return await _gemini_describe_video(video_path, mime, caption, duration)
    finally:
        # Удаляем временный файл после обработки (или при ошибке)
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
                logger.debug(f"🗑️ Удалён временный файл: {video_path}")
        except OSError as e:
            logger.debug(f"⚠️ Не удалось удалить временный файл {video_path}: {e}")


async def transcribe_audio(
    *,
    audio_path: str,
    mime: str = "audio/ogg",
    caption: str = "",
) -> str:
    """
    Возвращает транскрипцию голосового/аудио сообщения через Gemini.

    ВАЖНО: Удаление временного файла происходит в finally блоке этой функции.
    """
    if not audio_path:
        logger.error("audio_path обязателен")
        return ""

    try:
        return await _gemini_transcribe_audio(audio_path, mime, caption)
    finally:
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
                logger.debug(f"🗑️ Удалён временный аудиофайл: {audio_path}")
        except OSError as e:
            logger.debug(f"⚠️ Не удалось удалить временный аудиофайл {audio_path}: {e}")
