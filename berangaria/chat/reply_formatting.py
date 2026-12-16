"""Pure Telegram reply formatting and cleanup helpers."""

import re
from collections.abc import Callable

from berangaria.core.utils import strip_internal_tags

_FENCED_CODE_RE = re.compile(
    r"```(?:(?P<language>[A-Za-z0-9_+.-]+)[ \t]*\n)?(?P<body>.*?)```",
    flags=re.DOTALL,
)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^()\n]+(?:\([^()\n]*\)[^()\n]*)*)\)")
_BARE_URL_RE = re.compile(r"https?://(?:(?!&[lg]t;)[^\s<>\"'\ue000\ue001])+")
_WORD_CHAR_RE = re.compile(r"\w")

_BOLD_ITALIC_STAR_RE = re.compile(
    r"(?<!\*)\*\*\*(?!\*)(?!\s)(.+?)(?<!\s)(?<!\*)\*\*\*(?!\*)"
)
_BOLD_ITALIC_UNDER_RE = re.compile(
    r"(?<!\w)(?<!_)___(?!_)(?!\s)(.+?)(?<!\s)(?<!_)___(?!_)(?!\w)"
)
_BOLD_STAR_RE = re.compile(r"(?<!\*)\*\*(?!\*)(?!\s)(.+?)(?<!\s)(?<!\*)\*\*(?!\*)")
_BOLD_UNDER_RE = re.compile(
    r"(?<!\w)(?<!_)__(?!_)(?!\s)(.+?)(?<!\s)(?<!_)__(?!_)(?!\w)"
)
_ITALIC_STAR_RE = re.compile(
    r"(?<!\w)(?<!\*)\*(?!\*)(?!\s)(.+?)(?<!\s)(?<!\*)\*(?!\*)(?!\w)"
)
_ITALIC_UNDER_RE = re.compile(
    r"(?<!\w)(?<!_)_(?!_)(?!\s)(.+?)(?<!\s)(?<!_)_(?!_)(?!\w)"
)
_STRIKE_RE = re.compile(r"(?<!~)~~(?!~)(?!\s)(.+?)(?<!\s)(?<!~)~~(?!~)")
_SPOILER_RE = re.compile(r"(?<!\|)\|\|(?!\|)(?!\s)(.+?)(?<!\s)(?<!\|)\|\|(?!\|)")
_UNDERLINE_RE = re.compile(
    r"(?<!\w)(?<!\+)\+\+(?!\+)(?!\s)(.+?)(?<!\s)(?<!\+)\+\+(?!\+)(?!\w)"
)

_URL_TRAILING_DELIMS: tuple[tuple[str, bool], ...] = (
    ("***", False),
    ("___", True),
    ("**", False),
    ("__", True),
    ("~~", False),
    ("||", False),
    ("++", True),
    ("*", True),
    ("_", True),
)


def _is_word_char(ch: str) -> bool:
    return bool(ch and _WORD_CHAR_RE.match(ch))


def _has_unclosed_delim(line: str, pos: int, delim: str, *, word_bounded: bool) -> bool:
    """Return whether ``delim`` is currently open before ``pos`` on ``line``."""
    is_open = False
    dlen = len(delim)
    ch = delim[0]
    i = 0
    while i < pos:
        if (
            line.startswith(delim, i)
            and (i == 0 or line[i - 1] != ch)
            and (i + dlen >= len(line) or line[i + dlen] != ch)
        ):
            before = line[i - 1] if i > 0 else ""
            after = line[i + dlen] if i + dlen < len(line) else ""
            if not is_open:
                if (
                    after
                    and not after.isspace()
                    and (not word_bounded or not _is_word_char(before))
                ):
                    is_open = True
            elif (
                before
                and not before.isspace()
                and (not word_bounded or not _is_word_char(after))
            ):
                is_open = False
            i += dlen
        else:
            i += 1
    return is_open


def _protect_bare_urls(text: str, protect: Callable[[str], str]) -> str:
    """Replace bare HTTP(S) URLs with placeholders while leaving surrounding markup intact."""

    def replace_url(match: re.Match[str]) -> str:
        url = match.group(0)
        line_start = match.string.rfind("\n", 0, match.start()) + 1
        line = match.string[line_start : match.end()]
        rel_start = match.start() - line_start
        suffix = ""

        while True:
            if url.endswith(")") and url.count(")") > url.count("("):
                url = url[:-1]
                suffix = ")" + suffix
                continue
            if url.endswith("]") and url.count("]") > url.count("["):
                url = url[:-1]
                suffix = "]" + suffix
                continue
            if url and url[-1] in ".,!?:":
                suffix = url[-1] + suffix
                url = url[:-1]
                continue
            peeled = False
            for delim, word_bounded in _URL_TRAILING_DELIMS:
                if (
                    url.endswith(delim)
                    and len(url) > len("https://")
                    and _has_unclosed_delim(
                        line, rel_start, delim, word_bounded=word_bounded
                    )
                ):
                    url = url[: -len(delim)]
                    suffix = delim + suffix
                    peeled = True
                    break
            if not peeled:
                break

        return protect(url) + suffix

    return _BARE_URL_RE.sub(replace_url, text)


def _format_inline_html(text: str) -> str:
    """Apply inline Markdown formatting to HTML-escaped text."""
    # Triple markers must be handled before double/single markers.
    text = _BOLD_ITALIC_STAR_RE.sub(r"<b><i>\1</i></b>", text)
    text = _BOLD_ITALIC_UNDER_RE.sub(r"<b><i>\1</i></b>", text)
    text = _BOLD_STAR_RE.sub(r"<b>\1</b>", text)
    text = _BOLD_UNDER_RE.sub(r"<b>\1</b>", text)
    text = _ITALIC_STAR_RE.sub(r"<i>\1</i>", text)
    text = _ITALIC_UNDER_RE.sub(r"<i>\1</i>", text)
    text = _STRIKE_RE.sub(r"<s>\1</s>", text)
    text = _SPOILER_RE.sub(r"<tg-spoiler>\1</tg-spoiler>", text)
    text = _UNDERLINE_RE.sub(r"<u>\1</u>", text)
    return text


def _strip_inline_markdown(text: str) -> str:
    """Strip inline Markdown markers while preserving math, C++, and bullets."""
    text = _BOLD_ITALIC_STAR_RE.sub(r"\1", text)
    text = _BOLD_ITALIC_UNDER_RE.sub(r"\1", text)
    text = _BOLD_STAR_RE.sub(r"\1", text)
    text = _BOLD_UNDER_RE.sub(r"\1", text)
    text = _ITALIC_STAR_RE.sub(r"\1", text)
    text = _ITALIC_UNDER_RE.sub(r"\1", text)
    text = _STRIKE_RE.sub(r"\1", text)
    text = _SPOILER_RE.sub(r"\1", text)
    text = _UNDERLINE_RE.sub(r"\1", text)
    return text


def _restore_protected(text: str, protected: list[str]) -> str:
    """Restore placeholders in reverse order so nested placeholders unpack cleanly."""
    for index in range(len(protected) - 1, -1, -1):
        text = text.replace(f"\ue000{index}\ue001", protected[index])
    return text


def _replace_blockquotes(text: str) -> str:
    """Turn consecutive Markdown quote lines into one Telegram blockquote."""
    output: list[str] = []
    quote_lines: list[str] = []

    def flush_quote() -> None:
        if quote_lines:
            quote_body = "\n".join(quote_lines)
            output.append(f"<blockquote>{quote_body}</blockquote>")
            quote_lines.clear()

    for line in text.split("\n"):
        match = re.match(r"^[ \t]{0,3}&gt;[ \t]?(.*)$", line)
        if match:
            quote_lines.append(match.group(1))
        else:
            flush_quote()
            output.append(line)
    flush_quote()
    return "\n".join(output)


def markdown_to_html(text: str) -> str:
    """Convert the Markdown subset used by replies to Telegram HTML."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    protected: list[str] = []

    def protect(value: str) -> str:
        token = f"\ue000{len(protected)}\ue001"
        protected.append(value)
        return token

    def protect_fenced(match: re.Match[str]) -> str:
        body = match.group("body")
        language = match.group("language")
        if language:
            return protect(
                f'<pre><code class="language-{language}">{body}</code></pre>'
            )
        return protect(f"<pre>{body}</pre>")

    def protect_link(match: re.Match[str]) -> str:
        label = _format_inline_html(_protect_bare_urls(match.group(1), protect))
        url = match.group(2).replace('"', "&quot;")
        return protect(f'<a href="{url}">{label}</a>')

    text = _FENCED_CODE_RE.sub(protect_fenced, text)
    text = _INLINE_CODE_RE.sub(lambda match: protect(f"<code>{match.group(1)}</code>"), text)
    text = _replace_blockquotes(text)
    text = _LINK_RE.sub(protect_link, text)
    text = _protect_bare_urls(text, protect)
    text = _format_inline_html(text)
    return _restore_protected(text, protected)


def strip_markdown(text: str) -> str:
    """Remove reply Markdown while keeping readable fallback text."""
    protected: list[str] = []

    def protect(value: str) -> str:
        token = f"\ue000{len(protected)}\ue001"
        protected.append(value)
        return token

    def protect_link(match: re.Match[str]) -> str:
        label = _strip_inline_markdown(_protect_bare_urls(match.group(1), protect))
        url = match.group(2)
        return protect(f"{label} ({url})")

    text = _FENCED_CODE_RE.sub(lambda match: protect(match.group("body")), text)
    text = _INLINE_CODE_RE.sub(lambda match: protect(match.group(1)), text)
    text = re.sub(r"(?m)^[ \t]{0,3}>[ \t]?", "", text)
    text = _LINK_RE.sub(protect_link, text)
    text = _protect_bare_urls(text, protect)
    text = _strip_inline_markdown(text)
    return _restore_protected(text, protected)


def split_for_telegram(text: str, limit: int = 4096) -> list[str]:
    """Split text within Telegram's UTF-16 code-unit limit."""

    def utf16_len(value: str) -> int:
        return len(value.encode("utf-16-le")) // 2

    if utf16_len(text) <= limit:
        return [text]

    chunks: list[str] = []
    rest = text
    while rest:
        if utf16_len(rest) <= limit:
            chunks.append(rest)
            break
        low, high = 1, len(rest)
        while low < high:
            mid = (low + high + 1) // 2
            if utf16_len(rest[:mid]) <= limit:
                low = mid
            else:
                high = mid - 1
        cut = low
        window = rest[:cut]
        for separator in ("\n\n", "\n", " "):
            position = window.rfind(separator)
            if position > cut * 0.6:
                cut = position + len(separator)
                break
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return [chunk for chunk in chunks if chunk]


def is_parse_error(error: BaseException) -> bool:
    """Return whether Telegram rejected markup rather than delivery itself."""
    text = str(error).lower()
    return "parse" in text or "entity" in text or "entities" in text or "tag" in text


_SILENCE_RE = re.compile(
    r"^(?:"
    r"[\s.…\-—–·*\"'()]*"
    r"|"
    r"[\s.…\-—–·*\"'()]*"
    r"(?:молчу|молчит|молчание|промолч\w*|ничего\s+не\s+(?:скажу|отвечу)|"
    r"без\s+комментари\w*|воздержусь|пропущу|empty)"
    r"[\s.…\-—–·*\"'()!?]*"
    r")$",
    re.IGNORECASE,
)


_STRUCTURED_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*(?:>|#{1,6}\s|[-*•]\s|\d+[.)]\s)"
)
_STANDALONE_INLINE_CODE_RE = re.compile(r"^`[^`\n]+`$")


def split_conversational_bubbles(
    text: str,
    *,
    max_bubbles: int = 5,
    max_chars: int = 280,
    max_total_chars: int = 900,
) -> list[str] | None:
    """Split a short plain-text reply separated by blank lines into real bubbles.

    Returns ``None`` whenever the reply is a single bubble or contains
    structured/technical formatting (code blocks, lists, quotes, headings,
    standalone inline commands, or colon headers) that belongs in one message.
    """
    if not isinstance(text, str) or "\n\n" not in text:
        return None
    if "```" in text or _STRUCTURED_BLOCK_RE.search(text):
        return None

    parts = [part.strip() for part in re.split(r"\n{2,}", text.strip()) if part.strip()]
    if not (2 <= len(parts) <= max_bubbles):
        return None
    if sum(len(part) for part in parts) > max_total_chars:
        return None

    for part in parts:
        if len(part) > max_chars:
            return None
        if part.endswith(":"):
            return None
        if _STANDALONE_INLINE_CODE_RE.match(part):
            return None

    return parts


def clean_reply(reply: str) -> str:
    """Remove internal tokens and normalize model silence placeholders."""
    reply = strip_internal_tags(reply)
    if reply.endswith(".") and not reply.endswith("..."):
        reply = reply[:-1]
    if _SILENCE_RE.match(reply):
        return ""
    return reply
