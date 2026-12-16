"""Web search and SSRF-hardened URL reading (DeepSeek Search/Fetch + direct fallback)."""

from __future__ import annotations

import base64
import html
import io
import ipaddress
import json
import logging
import re
import socket
import time
import warnings
from collections.abc import Callable
from urllib.parse import parse_qs, quote, urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from berangaria.config import (
    DEEPSEEK_API_BASE,
    DEEPSEEK_API_KEY,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    SEARCH_PROVIDER,
)

logger = logging.getLogger(__name__)

# Process-global rate limiter for web_search: protects shared search budget.
_search_timestamps: list[float] = []
MAX_SEARCHES_PER_MINUTE = 10

RATE_LIMIT_PREFIX = "⚠️ Превышен лимит поисковых запросов"

DEEPSEEK_SEARCH_URL = f"{DEEPSEEK_API_BASE}/v1/tools/search"
DEEPSEEK_FETCH_URL = f"{DEEPSEEK_API_BASE}/v1/tools/fetch"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

READ_URL_MAX_CHARS = 4000
MAX_URL_REDIRECTS = 5
READ_URL_MAX_BYTES = 4 * 1024 * 1024
READ_URL_TOTAL_TIMEOUT = 30.0

_DIRECT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_PREFIX = ipaddress.IPv6Network("64:ff9b:1::/48")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_HOST_PORT_RE = re.compile(r"^[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+:\d+(?:[/?#]|$)")

_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }
)
_YOUTU_BE_HOSTS = frozenset({"youtu.be", "www.youtu.be"})
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_PLAYER_RESPONSE_RE = re.compile(
    r"""(?:var\s+|window\[["']|window\.)?ytInitialPlayerResponse(?:["']\])?\s*=\s*"""
)
_YT_CAPTION_TRACKS_FALLBACK_RE = re.compile(r'"captionTracks"\s*:\s*')
_VTT_TAG_RE = re.compile(r"<[^>]+>")
_GEMINI_BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "RECITATION",
    }
)


def _check_rate_limit() -> bool:
    """Return True when another search call is allowed within the 60s window."""
    current_time = time.time()
    _search_timestamps[:] = [
        ts for ts in _search_timestamps if current_time - ts < 60
    ]
    if len(_search_timestamps) >= MAX_SEARCHES_PER_MINUTE:
        return False
    _search_timestamps.append(current_time)
    return True


def _extract_search_items(data: object) -> list[dict]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if not isinstance(data, dict):
        return []
    for key in ("results", "data", "web_pages", "items"):
        val = data.get(key)
        if isinstance(val, list):
            return [item for item in val if isinstance(item, dict)]
        if isinstance(val, dict):
            for nested in ("results", "items", "value"):
                sub = val.get(nested)
                if isinstance(sub, list):
                    return [item for item in sub if isinstance(item, dict)]
    return []


def _format_search_items(items: list[dict], *, max_results: int, query: str) -> str:
    if not items:
        return f"По запросу '{query}' ничего не найдено."
    lines: list[str] = []
    for i, item in enumerate(items[:max_results], 1):
        href = str(item.get("url") or item.get("href") or item.get("link") or "").strip()
        title = str(
            item.get("title")
            or item.get("name")
            or item.get("site_name")
            or href
            or "Без заголовка"
        ).strip()
        raw_date = str(item.get("date") or "").strip()
        date_prefix = f"[{raw_date[:10]}] " if len(raw_date) >= 10 else ""
        snippet = str(
            item.get("snippet")
            or item.get("body")
            or item.get("content")
            or item.get("summary")
            or ""
        ).strip()
        if len(snippet) > 500:
            snippet = snippet[:500].rstrip() + "…"
        lines.append(f"{i}. {date_prefix}{title}\n{snippet}\n{href}".strip())
    return "\n\n".join(lines).strip()


def _deepseek_web_search(query: str, max_results: int = 5) -> str:
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "query": query[:128],
        "count": max(1, min(int(max_results or 5), 10)),
        "need_content": False,
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(DEEPSEEK_SEARCH_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return _format_search_items(
        _extract_search_items(data), max_results=max_results, query=query
    )


def _ddgs_web_search(
    query: str,
    max_results: int = 5,
    timelimit: str | None = None,
    region: str = "ru-ru",
) -> str:
    from ddgs import DDGS

    with DDGS() as ddgs:
        results = list(
            ddgs.text(
                query,
                max_results=max_results,
                region=region,
                timelimit=timelimit,
                safesearch="off",
            )
        )
    return _format_search_items(results, max_results=max_results, query=query)


def web_search(
    query: str,
    max_results: int = 5,
    timelimit: str | None = None,
    region: str = "ru-ru",
) -> str:
    if not _check_rate_limit():
        return f"{RATE_LIMIT_PREFIX} ({MAX_SEARCHES_PER_MINUTE}/мин). Попробуйте позже."

    query = (query or "").strip()
    if not query:
        return "Пустой поисковый запрос."

    if SEARCH_PROVIDER == "deepseek" and DEEPSEEK_API_KEY:
        try:
            return _deepseek_web_search(query, max_results=max_results)
        except Exception as exc:
            logger.warning(
                "🔍 [yellow]DeepSeek Search API недоступен (%s), пробуем fallback[/]",
                exc,
            )
            try:
                return _ddgs_web_search(
                    query,
                    max_results=max_results,
                    timelimit=timelimit,
                    region=region,
                )
            except Exception as fallback_exc:
                return f"Ошибка поиска: {fallback_exc}"

    try:
        return _ddgs_web_search(
            query,
            max_results=max_results,
            timelimit=timelimit,
            region=region,
        )
    except Exception as exc:
        return f"Ошибка поиска: {exc}"


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only for globally routable unicast public IP addresses.

    Rejects multicast, private, loopback, link-local, site-local, reserved,
    unspecified, and IPv6 addresses embedding non-public IPv4 addresses
    (IPv4-mapped, 6to4, Teredo, and NAT64).
    """
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.is_site_local or ip in _NAT64_LOCAL_PREFIX:
            return False
        if ip.ipv4_mapped is not None and not _is_public_ip(ip.ipv4_mapped):
            return False
        if ip.sixtofour is not None and not _is_public_ip(ip.sixtofour):
            return False
        if ip.teredo is not None and not all(_is_public_ip(addr) for addr in ip.teredo):
            return False
        if ip in _NAT64_WELL_KNOWN_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            if not _is_public_ip(embedded_v4):
                return False

    return bool(
        ip.is_global
        and not ip.is_multicast
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _normalize_url_scheme(url: str) -> str:
    """Prepend https:// only for bare host/path strings; preserve/lowercase explicit schemes."""
    match = _SCHEME_RE.match(url)
    if match:
        if not url.startswith("://", match.end() - 1) and _HOST_PORT_RE.match(url):
            return "https://" + url
        scheme = match.group(0)[:-1].lower()
        if scheme in {"http", "https"}:
            return scheme + url[match.end() - 1 :]
        return url
    return "https://" + url


def _ascii_hostname(hostname: str) -> str:
    """Convert an internationalized domain name to ASCII Punycode (IDNA)."""
    stripped = hostname.rstrip(".")
    if not stripped:
        raise ValueError("Некорректное имя хоста в URL.")
    try:
        ipaddress.ip_address(stripped.split("%", 1)[0])
        return hostname
    except ValueError:
        pass
    try:
        ascii_host = hostname.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError("Некорректное имя хоста в URL.") from exc
    if not ascii_host:
        raise ValueError("Некорректное имя хоста в URL.")
    return ascii_host


def _validate_public_url(url: str) -> str:
    """Reject URLs targeting non-HTTP schemes, credentials, or private/local IPs.

    Returns the first validated public IP so direct HTTP requests can pin it and
    prevent DNS rebinding between check and connect.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Разрешены только HTTP и HTTPS URL.")
    if not parsed.hostname:
        raise ValueError("В URL отсутствует имя хоста.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL с логином или паролем не поддерживаются.")

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("Некорректный порт в URL.") from exc

    try:
        literal = ipaddress.ip_address(parsed.hostname.split("%", 1)[0])
        addresses = [str(literal)]
    except ValueError:
        ascii_host = _ascii_hostname(parsed.hostname)
        try:
            addr_info = socket.getaddrinfo(
                ascii_host, port, type=socket.SOCK_STREAM
            )
        except socket.gaierror as exc:
            raise ValueError("Не удалось определить адрес сайта.") from exc
        addresses = list(
            dict.fromkeys(item[4][0].split("%", 1)[0] for item in addr_info)
        )
    if not addresses:
        raise ValueError("Сайт не имеет доступных IP-адресов.")

    for raw_ip in addresses:
        ip = ipaddress.ip_address(raw_ip)
        if not _is_public_ip(ip):
            raise ValueError("Доступ к локальным и служебным сетевым адресам запрещён.")

    return addresses[0]


def _pinned_request_args(url: str, validated_ip: str) -> tuple[str, dict[str, str]]:
    """Connect directly to the validated IP while preserving ASCII Host/SNI."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    try:
        host_ip = ipaddress.ip_address(hostname.split("%", 1)[0])
        host_for_header = f"[{hostname}]" if host_ip.version == 6 else hostname
    except ValueError:
        host_for_header = _ascii_hostname(hostname)
    host_header = f"{host_for_header}:{parsed.port}" if parsed.port else host_for_header
    ip = ipaddress.ip_address(validated_ip)
    literal = f"[{validated_ip}]" if ip.version == 6 else validated_ip
    netloc = f"{literal}:{parsed.port}" if parsed.port else literal
    return urlunparse(parsed._replace(netloc=netloc)), {"Host": host_header}


def _read_body_within_limit(
    response,
    max_bytes: int,
    *,
    deadline: float | None = None,
) -> bytes:
    """Stream response body while enforcing strict byte and time ceilings."""
    declared = _header_get(response.headers, "content-length").strip()
    if declared and declared.isascii() and declared.isdigit() and int(declared) > max_bytes:
        raise ValueError(
            f"Страница слишком большая ({int(declared) // 1024} КБ)."
        )
    if deadline is not None and time.monotonic() > deadline:
        raise httpx.ReadTimeout("Total read timeout exceeded")
    body = bytearray()
    for piece in response.iter_bytes():
        if deadline is not None and time.monotonic() > deadline:
            raise httpx.ReadTimeout("Total read timeout exceeded")
        body.extend(piece)
        if len(body) > max_bytes:
            raise ValueError(
                f"Страница слишком большая (> {max_bytes // 1024} КБ)."
            )
    return bytes(body)


def _deepseek_fetch_url(
    url: str, *, max_chars: int, timeout: float = 20.0
) -> str:
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(DEEPSEEK_FETCH_URL, json={"url": url}, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    if isinstance(data, dict):
        payload = data.get("data") if isinstance(data.get("data"), dict) else data
        title = str(payload.get("title") or "").strip()
        content = str(
            payload.get("content")
            or payload.get("markdown")
            or payload.get("text")
            or ""
        ).strip()
    else:
        title = ""
        content = ""

    if not content:
        raise ValueError("DeepSeek Fetch вернул пустой текст")

    result = f"Заголовок: {title}\n\n" if title else ""
    result += content[:max_chars]
    if len(content) > max_chars:
        result += "…"
    return result


class _DirectFetchError(Exception):
    """Non-retryable direct-fetch condition returned cleanly to the caller."""


class _UnsupportedContentTypeError(_DirectFetchError):
    def __init__(self, content_type: str) -> None:
        self.content_type = content_type
        super().__init__(
            f"Это не текстовая страница (тип: {content_type or 'неизвестен'})."
        )


class _TooManyRedirectsError(_DirectFetchError):
    def __init__(self) -> None:
        super().__init__(f"Слишком много перенаправлений (>{MAX_URL_REDIRECTS}).")


class _DeadlineExceededError(_DirectFetchError):
    def __init__(self) -> None:
        super().__init__("Превышено общее время чтения страницы.")


def _header_get(headers, name: str) -> str:
    """Case-insensitive header lookup supporting both httpx.Headers and plain dicts."""
    value = headers.get(name)
    if value is not None:
        return str(value)
    target = name.lower()
    for key, val in headers.items():
        if str(key).lower() == target:
            return str(val)
    return ""


def _media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def _is_json_media_type(media_type: str) -> bool:
    return media_type in {"application/json", "text/json"} or media_type.endswith("+json")


def _is_pdf_media_type(media_type: str) -> bool:
    return media_type in {"application/pdf", "application/x-pdf"}


def _is_supported_direct_content_type(content_type: str) -> bool:
    media_type = _media_type(content_type)
    return (
        _is_json_media_type(media_type)
        or _is_pdf_media_type(media_type)
        or "html" in content_type
        or "text" in content_type
        or "xml" in media_type
    )


def _is_youtube_oembed_content_type(content_type: str) -> bool:
    media_type = _media_type(content_type)
    return _is_json_media_type(media_type) or "text" in content_type


def _is_youtube_caption_content_type(content_type: str) -> bool:
    media_type = _media_type(content_type)
    return (
        _is_json_media_type(media_type)
        or "xml" in media_type
        or "text" in content_type
    )


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars == 1:
        return "…"
    return text[: max_chars - 1].rstrip() + "…"


def _direct_fetch_bytes(
    url: str,
    *,
    deadline: float,
    max_bytes: int = READ_URL_MAX_BYTES,
    extra_headers: dict[str, str] | None = None,
    content_type_predicate: Callable[[str], bool] | None = None,
) -> tuple[bytes, str, str, str]:
    """Fetch a URL using an ephemeral, SSRF-hardened, IP-pinned httpx.Client.

    Never pools clients across untrusted fetches, always disables automatic
    redirects, revalidates every redirect hop via ``_validate_public_url``,
    pins the validated IP with ASCII Host/SNI, and enforces byte/time ceilings.
    """
    headers: dict[str, str] = {"User-Agent": _DIRECT_USER_AGENT}
    if extra_headers:
        for key, value in extra_headers.items():
            if key.lower() != "host":
                headers[key] = value

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _DeadlineExceededError()
    validated_ip = _validate_public_url(url)

    timeout = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=5.0)
    with httpx.Client(
        timeout=timeout, follow_redirects=False, headers=headers
    ) as client:
        for hop in range(MAX_URL_REDIRECTS + 1):
            if hop > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _DeadlineExceededError()
                validated_ip = _validate_public_url(url)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _DeadlineExceededError()
            request_url, host_header = _pinned_request_args(url, validated_ip)
            sni_hostname = _ascii_hostname(urlparse(url).hostname or "")
            per_request_timeout = httpx.Timeout(
                connect=min(5.0, remaining),
                read=min(10.0, remaining),
                write=min(10.0, remaining),
                pool=min(5.0, remaining),
            )
            with client.stream(
                "GET",
                request_url,
                headers=host_header,
                extensions={"sni_hostname": sni_hostname},
                timeout=per_request_timeout,
            ) as r:
                status_code = getattr(r, "status_code", 200)
                location = _header_get(r.headers, "location")
                if status_code in {301, 302, 303, 307, 308} and location:
                    url = urljoin(url, location)
                    continue

                r.raise_for_status()
                content_type = _header_get(r.headers, "content-type").lower()
                if content_type_predicate is not None and not content_type_predicate(
                    content_type
                ):
                    raise _UnsupportedContentTypeError(content_type)
                raw_body = _read_body_within_limit(r, max_bytes, deadline=deadline)
                encoding = getattr(r, "encoding", None) or "utf-8"
                return raw_body, content_type, encoding, url

    raise _TooManyRedirectsError()


def _extract_youtube_video_id(url: str) -> str | None:
    """Return the 11-char YouTube video ID for real YouTube hostnames only."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return None
    host = (parsed.hostname or "").rstrip(".").lower()
    parts = [segment for segment in parsed.path.split("/") if segment]

    candidate = ""
    if host in _YOUTU_BE_HOSTS:
        if len(parts) == 1:
            candidate = parts[0]
    elif host in _YOUTUBE_HOSTS:
        if parts == ["watch"]:
            values = parse_qs(parsed.query).get("v")
            if values:
                candidate = values[0]
        elif len(parts) == 2 and parts[0] in {"shorts", "embed", "live", "v"}:
            candidate = parts[1]

    if candidate and _YOUTUBE_ID_RE.match(candidate):
        return candidate
    return None


def _extract_yt_player_response(html_text: str) -> dict | None:
    """Extract ytInitialPlayerResponse JSON object from YouTube watch HTML."""
    decoder = json.JSONDecoder()
    for match in _YT_PLAYER_RESPONSE_RE.finditer(html_text):
        start = match.end()
        while start < len(html_text) and html_text[start].isspace():
            start += 1
        if start >= len(html_text) or html_text[start] != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(html_text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _extract_caption_tracks_fallback(html_text: str) -> list[dict]:
    """Fallback extraction of captionTracks JSON array from watch HTML."""
    decoder = json.JSONDecoder()
    for match in _YT_CAPTION_TRACKS_FALLBACK_RE.finditer(html_text):
        start = match.end()
        while start < len(html_text) and html_text[start].isspace():
            start += 1
        if start >= len(html_text) or html_text[start] != "[":
            continue
        try:
            obj, _ = decoder.raw_decode(html_text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list):
            return [item for item in obj if isinstance(item, dict)]
    return []


def _prioritize_caption_tracks(tracks: list) -> list[dict]:
    """Sort captionTracks preferring ru > en > other, manual before auto."""
    valid: list[tuple[int, dict]] = []
    for idx, track in enumerate(tracks):
        if not isinstance(track, dict):
            continue
        base_url = track.get("baseUrl")
        if not isinstance(base_url, str) or not base_url.strip():
            continue
        valid.append((idx, track))

    def _priority(item: tuple[int, dict]) -> tuple[int, int, int]:
        idx, track = item
        lang = str(track.get("languageCode") or "").strip().lower()
        base_lang = re.split(r"[-_]", lang, maxsplit=1)[0]
        if base_lang == "ru":
            lang_rank = 0
        elif base_lang == "en":
            lang_rank = 1
        else:
            lang_rank = 2
        is_auto = 1 if str(track.get("kind") or "").strip().lower() == "asr" else 0
        return (lang_rank, is_auto, idx)

    valid.sort(key=_priority)
    return [track for _, track in valid]


def _parse_youtube_captions(
    raw_body: bytes,
    *,
    content_type: str = "",
    encoding: str = "utf-8",
) -> str:
    """Parse YouTube timedtext captions in JSON3, VTT, or XML (srv1/srv3)."""
    raw_text = (
        raw_body.decode(encoding or "utf-8", errors="replace")
        .lstrip("\ufeff")
        .strip()
    )
    if not raw_text:
        return ""

    media_type = _media_type(content_type)
    if _is_json_media_type(media_type) or raw_text.startswith("{"):
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and isinstance(data.get("events"), list):
            chunks: list[str] = []
            for event in data["events"]:
                if not isinstance(event, dict):
                    continue
                segs = event.get("segs")
                if not isinstance(segs, list):
                    continue
                piece = "".join(
                    seg.get("utf8", "")
                    for seg in segs
                    if isinstance(seg, dict) and isinstance(seg.get("utf8"), str)
                )
                cleaned = " ".join(html.unescape(piece).split())
                if cleaned:
                    chunks.append(cleaned)
            return " ".join(chunks).strip()

    if media_type == "text/vtt" or raw_text.startswith("WEBVTT"):
        vtt_chunks: list[str] = []
        lines = raw_text.splitlines()
        start_idx = 1 if lines and lines[0].startswith("WEBVTT") else 0
        for raw_line in lines[start_idx:]:
            line = raw_line.strip()
            if not line or "-->" in line or line.isdigit():
                continue
            if line.startswith(("NOTE", "Kind:", "Language:")):
                continue
            cleaned = " ".join(
                html.unescape(_VTT_TAG_RE.sub("", line)).split()
            )
            if cleaned and (not vtt_chunks or vtt_chunks[-1] != cleaned):
                vtt_chunks.append(cleaned)
        return " ".join(vtt_chunks).strip()

    if "<" in raw_text:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
            soup = BeautifulSoup(raw_text, "html.parser")
        nodes = soup.find_all("text")
        if not nodes:
            nodes = soup.find_all("p")
        if nodes:
            chunks = []
            for node in nodes:
                cleaned = " ".join(html.unescape(node.get_text()).split())
                if cleaned:
                    chunks.append(cleaned)
            if chunks:
                return " ".join(chunks).strip()

    return ""


def _format_duration(seconds: int) -> str:
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _read_youtube_url(
    video_id: str,
    *,
    deadline: float,
    max_chars: int = READ_URL_MAX_CHARS,
) -> str | None:
    """Fetch YouTube metadata via oEmbed and best-effort captions via watch page."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    oembed_url = (
        f"https://www.youtube.com/oembed?url={quote(watch_url, safe='')}&format=json"
    )

    title = ""
    author = ""
    duration_sec: int | None = None
    description = ""
    transcript = ""
    transcript_lang = ""

    # 1. Lightweight oEmbed metadata (SSRF-validated, pinned IP).
    if deadline - time.monotonic() > 0:
        try:
            oembed_body, _, _, _ = _direct_fetch_bytes(
                oembed_url,
                deadline=deadline,
                max_bytes=256 * 1024,
                content_type_predicate=_is_youtube_oembed_content_type,
            )
            oembed_data = json.loads(oembed_body.decode("utf-8-sig", errors="replace"))
            if isinstance(oembed_data, dict):
                title = str(oembed_data.get("title") or "").strip()
                author = str(oembed_data.get("author_name") or "").strip()
        except _DeadlineExceededError:
            pass
        except Exception as exc:
            logger.debug("🎬 YouTube oEmbed недоступен (%s): %s", video_id, exc)

    # 2. Best-effort watch page fetch for description and captionTracks.
    tracks: list[dict] = []
    if deadline - time.monotonic() > 0:
        try:
            watch_body, _, watch_enc, _ = _direct_fetch_bytes(
                watch_url,
                deadline=deadline,
                max_bytes=READ_URL_MAX_BYTES,
                extra_headers={"Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7"},
                content_type_predicate=lambda ct: "html" in ct or "text" in ct,
            )
            html_text = watch_body.decode(watch_enc, errors="replace")
            player_response = _extract_yt_player_response(html_text)
            if isinstance(player_response, dict):
                details = player_response.get("videoDetails")
                if isinstance(details, dict):
                    if not title:
                        title = str(details.get("title") or "").strip()
                    if not author:
                        author = str(details.get("author") or "").strip()
                    raw_len = details.get("lengthSeconds")
                    try:
                        parsed_len = int(raw_len) if raw_len is not None else 0
                    except (TypeError, ValueError):
                        parsed_len = 0
                    if parsed_len > 0:
                        duration_sec = parsed_len
                    description = str(details.get("shortDescription") or "").strip()

                captions = player_response.get("captions")
                if isinstance(captions, dict):
                    tracklist = captions.get("playerCaptionsTracklistRenderer")
                    if isinstance(tracklist, dict):
                        raw_tracks = tracklist.get("captionTracks")
                        if isinstance(raw_tracks, list):
                            tracks = [t for t in raw_tracks if isinstance(t, dict)]

            if not tracks:
                tracks = _extract_caption_tracks_fallback(html_text)

            if not title or (not description and not tracks):
                soup = BeautifulSoup(html_text, "html.parser")
                if not title:
                    meta_title = soup.find("meta", attrs={"name": "title"}) or soup.find(
                        "meta", attrs={"property": "og:title"}
                    )
                    if meta_title and meta_title.get("content"):
                        title = str(meta_title["content"]).strip()
                    elif soup.title and soup.title.string:
                        raw_title = soup.title.string.strip()
                        title = raw_title.removesuffix(" - YouTube").strip()
                if not description:
                    meta_desc = soup.find(
                        "meta", attrs={"name": "description"}
                    ) or soup.find("meta", attrs={"property": "og:description"})
                    if meta_desc and meta_desc.get("content"):
                        description = str(meta_desc["content"]).strip()
        except _DeadlineExceededError:
            pass
        except Exception as exc:
            logger.debug("🎬 YouTube watch page недоступен (%s): %s", video_id, exc)

    # 3. Best-effort caption track fetch (re-validated via _validate_public_url).
    for track in _prioritize_caption_tracks(tracks)[:2]:
        if deadline - time.monotonic() <= 0:
            break
        raw_base_url = str(track.get("baseUrl") or "").strip().replace("&amp;", "&")
        if not raw_base_url:
            continue
        caption_url = urljoin("https://www.youtube.com/", raw_base_url)
        try:
            cap_body, cap_ct, cap_enc, _ = _direct_fetch_bytes(
                caption_url,
                deadline=deadline,
                max_bytes=READ_URL_MAX_BYTES,
                content_type_predicate=_is_youtube_caption_content_type,
            )
        except ValueError as exc:
            logger.warning("🎬 [yellow]YouTube caption URL отклонён: %s[/]", exc)
            continue
        except _DeadlineExceededError:
            break
        except Exception as exc:
            logger.debug("🎬 YouTube caption fetch failed (%s): %s", video_id, exc)
            continue

        parsed_captions = _parse_youtube_captions(
            cap_body, content_type=cap_ct, encoding=cap_enc
        )
        if parsed_captions:
            transcript = parsed_captions
            transcript_lang = str(track.get("languageCode") or "").strip()
            break

    if not any((title, author, description, transcript)):
        return None

    header_lines: list[str] = []
    if title:
        header_lines.append(f"Заголовок: {title}")
    if author:
        header_lines.append(f"Канал: {author}")
    if duration_sec is not None:
        header_lines.append(f"Длительность: {_format_duration(duration_sec)}")

    sections: list[str] = []
    if header_lines:
        sections.append("\n".join(header_lines))

    if transcript:
        lang_suffix = f" ({transcript_lang})" if transcript_lang else ""
        sections.append(f"Субтитры{lang_suffix}:\n{transcript}")
        if description:
            sections.append(f"Описание:\n{description}")
    else:
        if header_lines:
            sections[0] += "\nСубтитры: недоступны"
        else:
            sections.append("Субтитры: недоступны")
        if description:
            sections.append(f"Описание:\n{description}")

    return _truncate_text("\n\n".join(sections), max_chars)


def _format_json_body(raw_body: bytes, *, max_chars: int) -> str:
    raw_text = raw_body.decode("utf-8-sig", errors="replace").strip()
    if not raw_text:
        return "Страница загрузилась, но текста на ней нет."
    try:
        parsed = json.loads(raw_text)
        formatted = json.dumps(parsed, ensure_ascii=False, indent=2)
    except json.JSONDecodeError:
        formatted = raw_text
    return _truncate_text(formatted, max_chars)


def _extract_gemini_text(resp_json: object) -> tuple[str, bool]:
    """Extract text from Gemini generateContent JSON, skipping thought parts."""
    if not isinstance(resp_json, dict):
        return "", False

    feedback = resp_json.get("promptFeedback")
    raw_block = feedback.get("blockReason") if isinstance(feedback, dict) else None
    block_reason = ""
    if isinstance(raw_block, str):
        cleaned = raw_block.strip()
        if cleaned and cleaned.upper() != "BLOCK_REASON_UNSPECIFIED":
            block_reason = cleaned

    candidates = resp_json.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return "", bool(block_reason)

    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    text_parts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict) or part.get("thought"):
                continue
            part_text = part.get("text")
            if isinstance(part_text, str):
                text_parts.append(part_text)
    text = "".join(text_parts).strip()
    finish_reason = str(candidate.get("finishReason") or "").upper()
    if (finish_reason in _GEMINI_BLOCKED_FINISH_REASONS or block_reason) and not text:
        return "", True
    return text, False


def _extract_pdf_text_local(pdf_bytes: bytes, *, max_chars: int) -> str:
    """Fast local PDF text extraction when pypdf or PyMuPDF is installed."""
    target_chars = max(max_chars + 512, 1024)

    try:
        import pypdf  # type: ignore[import-not-found]
    except ImportError:
        pypdf = None

    if pypdf is not None:
        try:
            reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            parts: list[str] = []
            total = 0
            for page in reader.pages:
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    parts.append(page_text)
                    total += len(page_text)
                    if total >= target_chars:
                        break
            text = "\n\n".join(parts).strip()
            if text:
                return text
        except Exception as exc:
            logger.debug("📄 pypdf extraction failed, falling back: %s", exc)

    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        fitz = None

    if fitz is not None:
        try:
            with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
                parts = []
                total = 0
                for page in doc:
                    page_text = (page.get_text("text") or "").strip()
                    if page_text:
                        parts.append(page_text)
                        total += len(page_text)
                        if total >= target_chars:
                            break
                text = "\n\n".join(parts).strip()
                if text:
                    return text
        except Exception as exc:
            logger.debug("📄 PyMuPDF extraction failed, falling back: %s", exc)

    return ""


def _extract_pdf_text_gemini(
    pdf_bytes: bytes,
    *,
    deadline: float,
    max_chars: int,
) -> str:
    """Extract PDF text via Gemini generateContent inline_data within deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _DeadlineExceededError()

    b64 = base64.b64encode(pdf_bytes).decode("ascii")
    prompt = (
        "Извлеки текстовое содержимое этого PDF-документа максимально точно на языке "
        "оригинала. Сохрани заголовки, списки, ключевые числа и таблицы в читаемом "
        f"текстовом виде (не более {max_chars} символов). "
        "Без собственных комментариев, оценок и вступлений."
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "application/pdf",
                            "data": b64,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": 2048,
        },
    }
    url = f"{GEMINI_API_BASE}/models/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}
    timeout = httpx.Timeout(
        connect=min(5.0, remaining),
        read=remaining,
        write=min(10.0, remaining),
        pool=min(5.0, remaining),
    )
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    text, blocked = _extract_gemini_text(data)
    if blocked:
        return "Не удалось извлечь текст из PDF (ограничения безопасности модели)."
    if not text:
        return "PDF загрузился, но текст из него извлечь не удалось."
    return _truncate_text(text, max_chars)


def _extract_pdf_text(
    pdf_bytes: bytes,
    *,
    deadline: float,
    max_chars: int,
) -> str:
    if not pdf_bytes:
        return "PDF загрузился, но текста в нём нет."
    if b"%PDF-" not in pdf_bytes[:1024]:
        return "Файл не является корректным PDF-документом."

    local_text = _extract_pdf_text_local(pdf_bytes, max_chars=max_chars)
    if local_text:
        return _truncate_text(local_text, max_chars)

    if not GEMINI_API_KEY:
        return (
            "Чтение PDF недоступно: не установлен локальный парсер PDF "
            "и не настроен GEMINI_API_KEY."
        )

    try:
        return _extract_pdf_text_gemini(
            pdf_bytes, deadline=deadline, max_chars=max_chars
        )
    except _DeadlineExceededError as exc:
        return str(exc)
    except httpx.TimeoutException:
        return "Превышено общее время чтения страницы."
    except Exception as exc:
        logger.warning("📄 [yellow]Ошибка чтения PDF через Gemini: %s[/]", exc)
        return f"Не удалось извлечь текст из PDF: {exc}"


def _direct_read_url(
    url: str,
    *,
    max_chars: int = READ_URL_MAX_CHARS,
    deadline: float | None = None,
) -> str:
    """SSRF-hardened direct HTTP fetch for HTML, plain text, JSON, and PDF."""
    effective_deadline = (
        deadline if deadline is not None else time.monotonic() + READ_URL_TOTAL_TIMEOUT
    )
    try:
        raw_body, content_type, encoding, _ = _direct_fetch_bytes(
            url,
            deadline=effective_deadline,
            max_bytes=READ_URL_MAX_BYTES,
            content_type_predicate=_is_supported_direct_content_type,
        )
    except _DirectFetchError as exc:
        return str(exc)

    media_type = _media_type(content_type)
    if _is_json_media_type(media_type):
        return _format_json_body(raw_body, max_chars=max_chars)

    if _is_pdf_media_type(media_type):
        return _extract_pdf_text(
            raw_body, deadline=effective_deadline, max_chars=max_chars
        )

    if "html" not in content_type and "xml" not in media_type:
        text = raw_body.decode(encoding, errors="replace").strip()
        if not text:
            return "Страница загрузилась, но текста на ней нет."
        return _truncate_text(text, max_chars)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(
            raw_body.decode(encoding, errors="replace"), "html.parser"
        )
    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "header",
            "footer",
            "nav",
            "aside",
            "svg",
            "form",
            "iframe",
        ]
    ):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    text = " ".join(soup.get_text(separator=" ").split())
    if not text:
        return "Страница загрузилась, но текста на ней нет."

    result = f"Заголовок: {title}\n\n" if title else ""
    result += text[:max_chars]
    if len(text) > max_chars:
        result += "…"
    return result


def read_url(url: str, max_chars: int = READ_URL_MAX_CHARS) -> str:
    """Validate URL against SSRF, then read via YouTube, DeepSeek Fetch, or direct HTTP."""
    url = (url or "").strip()
    if not url:
        return "Пустой URL."
    url = _normalize_url_scheme(url)

    try:
        # Security boundary: always validate scheme, credentials, and public IP first.
        _validate_public_url(url)

        video_id = _extract_youtube_video_id(url)
        if video_id:
            deadline = time.monotonic() + READ_URL_TOTAL_TIMEOUT
            yt_result = _read_youtube_url(
                video_id, deadline=deadline, max_chars=max_chars
            )
            if yt_result is not None:
                return yt_result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "Превышено общее время чтения страницы."
            if SEARCH_PROVIDER == "deepseek" and DEEPSEEK_API_KEY:
                try:
                    return _deepseek_fetch_url(
                        url, max_chars=max_chars, timeout=min(20.0, remaining)
                    )
                except Exception as exc:
                    logger.warning(
                        "🔗 [yellow]DeepSeek Fetch fallback для YouTube не удался (%s)[/]",
                        exc,
                    )
            return "Не удалось загрузить данные видео YouTube."

        if SEARCH_PROVIDER == "deepseek" and DEEPSEEK_API_KEY:
            try:
                return _deepseek_fetch_url(url, max_chars=max_chars)
            except Exception as exc:
                logger.warning(
                    "🔗 [yellow]DeepSeek Fetch API недоступен (%s), читаем напрямую[/]",
                    exc,
                )

        return _direct_read_url(url, max_chars=max_chars)
    except ValueError as e:
        return f"URL отклонён: {e}"
    except httpx.HTTPStatusError as e:
        return f"Страница недоступна (HTTP {e.response.status_code})."
    except Exception as e:
        return f"Ошибка чтения страницы: {e}"
