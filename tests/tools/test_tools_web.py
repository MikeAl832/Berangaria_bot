"""
Характеризационные тесты berangaria/tools/web.py: rate limiter и read_url.
Сеть не трогаем — httpx.Client подменяется фейком.
"""
import base64
import ipaddress
import json
import sys
import types
from typing import ClassVar

import pytest

from berangaria.tools import web as tools

# ---------- _check_rate_limit ----------

def test_rate_limit_allows_up_to_max_then_blocks():
    tools._search_timestamps.clear()
    allowed = [tools._check_rate_limit() for _ in range(tools.MAX_SEARCHES_PER_MINUTE)]
    assert all(allowed)
    # следующий сверх лимита — запрещён
    assert tools._check_rate_limit() is False
    tools._search_timestamps.clear()


def test_web_search_reports_when_rate_limited(monkeypatch):
    # Забиваем лимит вручную
    tools._search_timestamps.clear()
    for _ in range(tools.MAX_SEARCHES_PER_MINUTE):
        tools._check_rate_limit()
    out = tools.web_search("что угодно")
    assert "лимит" in out.lower()
    tools._search_timestamps.clear()


# ---------- read_url ----------

def test_read_url_empty():
    assert tools.read_url("") == "Пустой URL."
    assert tools.read_url("   ") == "Пустой URL."


HTML = b"<html><head><title>T</title></head><body>\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82 \xd0\xbc\xd0\xb8\xd1\x80</body></html>"


class _FakeResponse:
    def __init__(self, url, *, body=HTML, status_code=200, headers=None):
        self.url = url
        self.status_code = status_code
        self.headers = headers if headers is not None else {"content-type": "text/html"}
        self.encoding = "utf-8"
        self._body = body
        self.body_read = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_bytes(self):
        self.body_read = True
        for offset in range(0, len(self._body), 64):
            yield self._body[offset:offset + 64]

    def raise_for_status(self):
        pass


class _FakeClient:
    """Ловит запрос, с которым реально пошёл read_url."""
    captured: ClassVar[dict] = {}
    responses: ClassVar[list] = []

    def __init__(self, *a, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def stream(self, method, url, **kwargs):
        _FakeClient.captured = {
            "method": method,
            "url": url,
            "headers": kwargs.get("headers") or {},
            "extensions": kwargs.get("extensions") or {},
        }
        _FakeClient.responses.append(_FakeClient.captured)
        return self.make_response(url)

    def make_response(self, url):
        return _FakeResponse(url)


def _resolve_to(monkeypatch, *addresses):
    """Подменяет DNS фиксированным списком адресов и включает прямой HTTP-ридер."""
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    queue = list(addresses)

    def fake_getaddrinfo(host, port, **kw):
        value = queue.pop(0) if len(queue) > 1 else queue[0]
        return [(tools.socket.AF_INET, tools.socket.SOCK_STREAM, 6, "", (value, port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)


def test_read_url_prepends_https_scheme(monkeypatch):
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _resolve_to(monkeypatch, "93.184.216.34")
    _FakeClient.responses.clear()

    result = tools.read_url("example.com")

    # Подключаемся к проверенному адресу, имя хоста уходит в Host/SNI.
    assert _FakeClient.captured["url"] == "https://93.184.216.34"
    assert _FakeClient.captured["headers"]["Host"] == "example.com"
    assert _FakeClient.captured["extensions"]["sni_hostname"] == "example.com"
    assert "Привет мир" in result


def test_read_url_keeps_existing_scheme_and_path(monkeypatch):
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _resolve_to(monkeypatch, "93.184.216.34")
    _FakeClient.responses.clear()

    tools.read_url("http://example.com/page")

    assert _FakeClient.captured["url"] == "http://93.184.216.34/page"
    assert _FakeClient.captured["headers"]["Host"] == "example.com"


def test_read_url_rejects_private_address(monkeypatch):
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url("http://127.0.0.1:6333/collections")

    assert "отклонён" in result.lower()
    assert "локальным" in result.lower()
    assert _FakeClient.responses == []


def test_read_url_pins_validated_ip_against_dns_rebinding(monkeypatch):
    """Второй resolve не должен существовать.

    Хост с чередующимися A-записями (публичный / 127.0.0.1) иначе выигрывает
    примерно каждую вторую попытку: валидация видит публичный адрес, а httpx
    делает собственный getaddrinfo и уходит на внутренний.
    """
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _resolve_to(monkeypatch, "93.184.216.34", "127.0.0.1")
    _FakeClient.responses.clear()

    tools.read_url("http://rebind.example/page")

    assert _FakeClient.captured["url"] == "http://93.184.216.34/page"
    assert "127.0.0.1" not in _FakeClient.captured["url"]


def test_read_url_revalidates_redirect_target(monkeypatch):
    class RedirectClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url,
                status_code=302,
                headers={"location": "http://127.0.0.1/private"},
            )

    monkeypatch.setattr(tools.httpx, "Client", RedirectClient)
    _resolve_to(monkeypatch, "93.184.216.34")
    RedirectClient.responses.clear()

    result = tools.read_url("https://example.com/redirect")

    assert "отклонён" in result.lower()
    assert len(RedirectClient.responses) == 1


def test_read_url_rejects_oversized_body(monkeypatch):
    class HugeClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(url, body=b"x" * (tools.READ_URL_MAX_BYTES + 1024))

    monkeypatch.setattr(tools.httpx, "Client", HugeClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://example.com/huge")

    assert "слишком большая" in result.lower()


def test_read_url_trusts_content_length_before_reading(monkeypatch):
    class DeclaredHugeClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url,
                headers={
                    "content-type": "text/html",
                    "content-length": str(tools.READ_URL_MAX_BYTES * 10),
                },
            )

    monkeypatch.setattr(tools.httpx, "Client", DeclaredHugeClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://example.com/declared-huge")

    assert "слишком большая" in result.lower()


def test_read_url_does_not_read_body_of_non_text_response(monkeypatch):
    captured_response = {}

    class BinaryClient(_FakeClient):
        def make_response(self, url):
            response = _FakeResponse(
                url,
                body=b"\x00" * 1024,
                headers={"content-type": "application/octet-stream"},
            )
            captured_response["response"] = response
            return response

    monkeypatch.setattr(tools.httpx, "Client", BinaryClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://example.com/file.bin")

    assert "не текстовая страница" in result.lower()
    assert captured_response["response"].body_read is False


def test_read_url_rejects_non_http_scheme(monkeypatch):
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url("gopher://example.com/x")

    # Схема дописывается только при её отсутствии, поэтому gopher доходит до
    # валидатора и отклоняется там.
    assert "отклонён" in result.lower()
    assert _FakeClient.responses == []


def test_read_url_rejects_credentials_in_url(monkeypatch):
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _resolve_to(monkeypatch, "93.184.216.34")
    _FakeClient.responses.clear()

    result = tools.read_url("https://user:pass@example.com/page")

    assert "отклонён" in result.lower()
    assert _FakeClient.responses == []


def test_read_url_stops_after_max_redirects(monkeypatch):
    class LoopClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url,
                status_code=302,
                headers={"location": "https://example.com/next"},
            )

    monkeypatch.setattr(tools.httpx, "Client", LoopClient)
    _resolve_to(monkeypatch, "93.184.216.34")
    LoopClient.responses.clear()

    result = tools.read_url("https://example.com/start")

    assert "перенаправлений" in result.lower()
    assert len(LoopClient.responses) == tools.MAX_URL_REDIRECTS + 1


def test_read_url_client_disables_automatic_redirects(monkeypatch):
    """follow_redirects=False обязателен: иначе httpx уйдёт по цепочке сам."""
    captured_kwargs = {}

    class RecordingClient(_FakeClient):
        def __init__(self, *a, **kw):
            captured_kwargs.update(kw)

    monkeypatch.setattr(tools.httpx, "Client", RecordingClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    tools.read_url("https://example.com/page")

    assert captured_kwargs["follow_redirects"] is False


def test_deepseek_search_formats_results(monkeypatch):
    tools._search_timestamps.clear()
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "deepseek")
    monkeypatch.setattr(tools, "DEEPSEEK_API_KEY", "ds-test-key")
    captured = {}

    class SearchClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, *, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers

            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {
                        "results": [
                            {
                                "title": "DeepSeek V4.1",
                                "snippet": "Native vision and search",
                                "url": "https://api-docs.deepseek.com/news",
                            }
                        ]
                    }

            return R()

    monkeypatch.setattr(tools.httpx, "Client", SearchClient)
    out = tools.web_search("DeepSeek V4.1", max_results=3)
    assert captured["url"].endswith("/v1/tools/search")
    assert captured["headers"]["Authorization"] == "Bearer ds-test-key"
    assert "DeepSeek V4.1" in out
    assert "Native vision and search" in out
    assert "https://api-docs.deepseek.com/news" in out
    tools._search_timestamps.clear()


def test_deepseek_fetch_validates_ssrf_before_calling_api(monkeypatch):
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "deepseek")
    monkeypatch.setattr(tools, "DEEPSEEK_API_KEY", "ds-test-key")
    called = []

    class BoomClient:
        def __init__(self, *a, **kw):
            called.append(1)

    monkeypatch.setattr(tools.httpx, "Client", BoomClient)
    out = tools.read_url("http://127.0.0.1:6333/collections")
    assert "отклонён" in out.lower()
    assert called == []


def test_deepseek_fetch_returns_markdown_content(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "deepseek")
    monkeypatch.setattr(tools, "DEEPSEEK_API_KEY", "ds-test-key")
    captured = {}

    class FetchClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, *, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json

            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {
                        "title": "Example Page",
                        "content": "# Markdown body\nЧистый текст страницы.",
                    }

            return R()

    monkeypatch.setattr(tools.httpx, "Client", FetchClient)
    out = tools.read_url("https://example.com/article")
    assert captured["url"].endswith("/v1/tools/fetch")
    assert captured["json"] == {"url": "https://example.com/article"}
    assert "Заголовок: Example Page" in out
    assert "Чистый текст страницы" in out


# ---------- _is_public_ip / SSRF hardening ----------


@pytest.mark.parametrize(
    "raw_ip",
    [
        # IPv4 multicast
        "224.0.0.1",
        "239.255.255.250",
        # IPv6 multicast
        "ff02::1",
        "ff0e::1",
        # NAT64 well-known prefix embedding loopback / IMDS / private / multicast
        "64:ff9b::127.0.0.1",
        "64:ff9b::7f00:1",
        "64:ff9b::169.254.169.254",
        "64:ff9b::10.0.0.1",
        "64:ff9b::224.0.0.1",
        # NAT64 local-use prefix
        "64:ff9b:1::127.0.0.1",
        "64:ff9b:1::93.184.216.34",
        # Deprecated site-local & IPv4-embedded IPv6 forms
        "fec0::1",
        "::ffff:127.0.0.1",
        "::ffff:224.0.0.1",
        "::ffff:169.254.169.254",
        "2002:7f00:0001::1",
        "2001:0000:7f00:0001:0000:0000:80ff:fffe",
        # Standard non-public IPv4 / IPv6
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "240.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
    ],
)
def test_is_public_ip_rejects_multicast_nat64_and_non_public(raw_ip):
    assert tools._is_public_ip(ipaddress.ip_address(raw_ip)) is False


@pytest.mark.parametrize(
    "raw_ip",
    [
        "93.184.216.34",
        "1.1.1.1",
        "2606:2800:220:1:248:1893:25c8:1946",
    ],
)
def test_is_public_ip_accepts_public_ipv4_and_ipv6(raw_ip):
    assert tools._is_public_ip(ipaddress.ip_address(raw_ip)) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://224.0.0.1/",
        "http://239.255.255.250:1900/",
        "http://[ff02::1]/",
        "http://[ff0e::1]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[64:ff9b::169.254.169.254]/latest/meta-data/",
        "http://[64:ff9b::10.0.0.1]/",
        "http://[64:ff9b:1::127.0.0.1]/",
        "http://[fec0::1]/",
        "http://[::ffff:224.0.0.1]/",
    ],
)
def test_read_url_rejects_multicast_and_nat64_literals(monkeypatch, url):
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url(url)

    assert "отклонён" in result.lower()
    assert "локальным" in result.lower()
    assert _FakeClient.responses == []


@pytest.mark.parametrize(
    "resolved_ips",
    [
        ["224.0.0.1"],
        ["239.255.255.250"],
        ["ff02::1"],
        ["ff0e::1"],
        ["64:ff9b::127.0.0.1"],
        ["64:ff9b::169.254.169.254"],
        ["64:ff9b::10.0.0.1"],
        ["93.184.216.34", "64:ff9b::169.254.169.254"],
        ["93.184.216.34", "224.0.0.1"],
    ],
)
def test_read_url_rejects_dns_resolving_to_multicast_or_nat64(monkeypatch, resolved_ips):
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    def fake_getaddrinfo(host, port, **kw):
        entries = []
        for addr in resolved_ips:
            parsed_ip = ipaddress.ip_address(addr)
            family = (
                tools.socket.AF_INET6
                if parsed_ip.version == 6
                else tools.socket.AF_INET
            )
            sockaddr = (addr, port, 0, 0) if parsed_ip.version == 6 else (addr, port)
            entries.append((family, tools.socket.SOCK_STREAM, 6, "", sockaddr))
        return entries

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)

    result = tools.read_url("https://ssrf.example/check")

    assert "отклонён" in result.lower()
    assert "локальным" in result.lower()
    assert _FakeClient.responses == []


@pytest.mark.parametrize(
    ("url", "expected_pinned_url"),
    [
        ("https://93.184.216.34/page", "https://93.184.216.34/page"),
        ("https://1.1.1.1/", "https://1.1.1.1/"),
        (
            "https://[2606:2800:220:1:248:1893:25c8:1946]/page",
            "https://[2606:2800:220:1:248:1893:25c8:1946]/page",
        ),
    ],
)
def test_read_url_accepts_public_ipv4_and_ipv6_literals(
    monkeypatch, url, expected_pinned_url
):
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url(url)

    assert _FakeClient.captured["url"] == expected_pinned_url
    assert "Привет мир" in result


def test_read_url_accepts_dns_resolving_to_public_ipv6(monkeypatch):
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    public_v6 = "2606:2800:220:1:248:1893:25c8:1946"

    def fake_getaddrinfo(host, port, **kw):
        return [
            (
                tools.socket.AF_INET6,
                tools.socket.SOCK_STREAM,
                6,
                "",
                (public_v6, port, 0, 0),
            )
        ]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)

    result = tools.read_url("https://ipv6.example/page")

    assert _FakeClient.captured["url"] == f"https://[{public_v6}]/page"
    assert _FakeClient.captured["headers"]["Host"] == "ipv6.example"
    assert _FakeClient.captured["extensions"]["sni_hostname"] == "ipv6.example"
    assert "Привет мир" in result


# ---------- M5: case-insensitive HTTP(S) & non-HTTP scheme rejection without DNS ----------


@pytest.mark.parametrize(
    ("raw_url", "expected_url", "expected_host"),
    [
        ("HTTPS://example.com/Path", "https://93.184.216.34/Path", "example.com"),
        ("HTTP://example.com/Test", "http://93.184.216.34/Test", "example.com"),
        (
            "example.com:8080/path",
            "https://93.184.216.34:8080/path",
            "example.com:8080",
        ),
    ],
)
def test_read_url_normalizes_case_insensitive_http_schemes(
    monkeypatch, raw_url, expected_url, expected_host
):
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _resolve_to(monkeypatch, "93.184.216.34")
    _FakeClient.responses.clear()

    result = tools.read_url(raw_url)

    assert _FakeClient.captured["url"] == expected_url
    assert _FakeClient.captured["headers"]["Host"] == expected_host
    assert "Привет мир" in result


@pytest.mark.parametrize(
    "bad_url",
    [
        "gopher://example.com/x",
        "GOPHER://example.com/x",
        "file:///etc/passwd",
        "file:/etc/passwd",
        "ftp://example.com/file.txt",
        "javascript:alert(1)",
        "javascript:123",
    ],
)
def test_read_url_rejects_non_http_schemes_without_dns_lookup(monkeypatch, bad_url):
    dns_calls = []

    def fail_dns(host, port, **kw):
        dns_calls.append((host, port))
        raise AssertionError(f"Unexpected DNS lookup for {host!r}")

    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    monkeypatch.setattr(tools.socket, "getaddrinfo", fail_dns)
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url(bad_url)

    assert "отклонён" in result.lower()
    assert "http и https" in result.lower()
    assert dns_calls == []
    assert _FakeClient.responses == []


# ---------- M6: IDN / Punycode support ----------


@pytest.mark.parametrize(
    ("raw_url", "expected_url", "expected_host"),
    [
        (
            "https://пример.рф/test",
            "https://93.184.216.34/test",
            "xn--e1afmkfd.xn--p1ai",
        ),
        (
            "HTTPS://пример.рф:8443/test",
            "https://93.184.216.34:8443/test",
            "xn--e1afmkfd.xn--p1ai:8443",
        ),
        (
            "пример.рф/test",
            "https://93.184.216.34/test",
            "xn--e1afmkfd.xn--p1ai",
        ),
    ],
)
def test_read_url_encodes_idn_to_punycode_for_dns_host_and_sni(
    monkeypatch, raw_url, expected_url, expected_host
):
    dns_hosts = []

    def fake_getaddrinfo(host, port, **kw):
        dns_hosts.append(host)
        return [
            (tools.socket.AF_INET, tools.socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
        ]

    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "ddgs")
    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url(raw_url)

    assert dns_hosts == ["xn--e1afmkfd.xn--p1ai", "xn--e1afmkfd.xn--p1ai"]
    assert _FakeClient.captured["url"] == expected_url
    assert _FakeClient.captured["headers"]["Host"] == expected_host
    assert _FakeClient.captured["extensions"]["sni_hostname"] == "xn--e1afmkfd.xn--p1ai"
    # Verify httpx.Request accepts the generated Host/SNI without UnicodeEncodeError.
    req = tools.httpx.Request(
        "GET",
        _FakeClient.captured["url"],
        headers=_FakeClient.captured["headers"],
        extensions=_FakeClient.captured["extensions"],
    )
    assert req.headers["host"] == expected_host
    assert "Привет мир" in result


# ---------- M7: total read deadline during body streaming & per-request timeout cap ----------


def test_read_body_within_limit_aborts_slow_drip_stream_at_deadline(monkeypatch):
    clock = {"now": 100.0}
    chunks_yielded = 0

    class SlowResponse:
        headers: ClassVar[dict[str, str]] = {"content-type": "text/html"}

        def iter_bytes(self):
            nonlocal chunks_yielded
            for piece in (b"chunk1", b"chunk2", b"chunk3", b"chunk4"):
                chunks_yielded += 1
                clock["now"] += 4.0
                yield piece

    monkeypatch.setattr(tools.time, "monotonic", lambda: clock["now"])

    with pytest.raises(tools.httpx.ReadTimeout, match="Total read timeout exceeded"):
        tools._read_body_within_limit(SlowResponse(), 1024, deadline=105.0)

    # Stopped immediately on the chunk that crossed the deadline, not reading the rest.
    assert chunks_yielded == 2


def test_read_url_aborts_slow_drip_body_and_caps_per_request_timeout(monkeypatch):
    clock = {"now": 1000.0}
    captured_timeouts = []
    chunks_yielded = 0

    class SlowDripResponse(_FakeResponse):
        def iter_bytes(self):
            nonlocal chunks_yielded
            self.body_read = True
            for piece in (b"<html><body>a", b"b", b"c", b"d</body></html>"):
                chunks_yielded += 1
                clock["now"] += 2.0
                yield piece

    class TimeoutRecordingClient(_FakeClient):
        def stream(self, method, url, **kwargs):
            captured_timeouts.append(kwargs.get("timeout"))
            return SlowDripResponse(url)

    monkeypatch.setattr(tools, "READ_URL_TOTAL_TIMEOUT", 3.0)
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(tools.httpx, "Client", TimeoutRecordingClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://example.com/slow")

    assert "total read timeout exceeded" in result.lower()
    assert chunks_yielded == 2
    assert len(captured_timeouts) == 1
    assert captured_timeouts[0].read <= 3.0
    assert captured_timeouts[0].connect <= 3.0


# ---------- YouTube support ----------


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtube.com/watch?v=dQw4w9WgXcQ&t=42s&list=PL123", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=AbCdEf_12-3", "AbCdEf_12-3"),
        ("https://music.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share", "dQw4w9WgXcQ"),
        ("https://youtube.com/shorts/dQw4w9WgXcQ/", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc&t=15", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_youtube_video_id_accepts_valid_urls(url, expected_id):
    assert tools._extract_youtube_video_id(url) == expected_id


@pytest.mark.parametrize(
    "url",
    [
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.evil.example/watch?v=dQw4w9WgXcQ",
        "https://evil.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://fake-youtu.be/dQw4w9WgXcQ",
        "https://youtu.be.evil.example/dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=toolong123456",
        "https://www.youtube.com/watch?v=bad!char123",
        "https://www.youtube.com/@mkbhd",
        "https://www.youtube.com/playlist?list=PL123",
        "https://youtu.be/dQw4w9WgXcQ/extra",
        "http://127.0.0.1/watch?v=dQw4w9WgXcQ",
        "javascript://youtube.com/watch?v=dQw4w9WgXcQ",
    ],
)
def test_extract_youtube_video_id_rejects_lookalikes_and_invalid_ids(url):
    assert tools._extract_youtube_video_id(url) is None


class _StatusErrorResponse(_FakeResponse):
    def raise_for_status(self):
        if self.status_code >= 400:
            req = tools.httpx.Request("GET", self.url)
            resp = tools.httpx.Response(self.status_code, request=req)
            raise tools.httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=req, response=resp
            )


def _make_watch_html(player_response: dict) -> bytes:
    payload = json.dumps(player_response, ensure_ascii=False)
    return (
        "<html><head><title>Ignored - YouTube</title></head>"
        f"<body><script>var ytInitialPlayerResponse = {payload}; var meta = 1;</script></body>"
        "</html>"
    ).encode()


def test_read_url_youtube_prefers_russian_xml_captions_before_deepseek(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "SEARCH_PROVIDER", "deepseek")
    monkeypatch.setattr(tools, "DEEPSEEK_API_KEY", "ds-test-key")

    oembed_body = json.dumps(
        {"title": "Как работает CPU", "author_name": "Tech Channel"},
        ensure_ascii=False,
    ).encode("utf-8")
    watch_html = _make_watch_html(
        {
            "videoDetails": {
                "title": "Как работает CPU",
                "author": "Tech Channel",
                "lengthSeconds": "754",
                "shortDescription": "Краткое описание ролика.",
            },
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=de",
                            "languageCode": "de",
                        },
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=en",
                            "languageCode": "en",
                        },
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=ru&kind=asr",
                            "languageCode": "ru",
                            "kind": "asr",
                        },
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=ru",
                            "languageCode": "ru",
                        },
                    ]
                }
            },
        }
    )
    caption_xml = (
        b'<?xml version="1.0" encoding="utf-8" ?>'
        b"<transcript>"
        b'<text start="0.0" dur="2.0">\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82 &amp;#39;\xd0\xbc\xd0\xb8\xd1\x80&amp;#39;</text>'
        b'<text start="2.0" dur="2.0">\xd0\x9a\xd1\x8d\xd1\x88\nL1 \xd0\xb8 L2</text>'
        b"</transcript>"
    )

    stream_calls = []
    post_calls = []
    client_inits = []

    class YouTubeClient:
        def __init__(self, *a, **kw):
            client_inits.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, **kw):
            post_calls.append(url)
            raise AssertionError("DeepSeek Fetch should not run when YouTube handler succeeds")

        def stream(self, method, url, **kw):
            stream_calls.append({"url": url, "headers": kw.get("headers") or {}})
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url, body=oembed_body, headers={"content-type": "application/json"}
                )
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html; charset=utf-8"}
                )
            if "/api/timedtext" in url:
                assert "lang=ru" in url and "kind=asr" not in url
                return _StatusErrorResponse(
                    url, body=caption_xml, headers={"content-type": "text/xml; charset=utf-8"}
                )
            raise AssertionError(f"Unexpected stream URL: {url}")

    monkeypatch.setattr(tools.httpx, "Client", YouTubeClient)

    result = tools.read_url("https://youtu.be/dQw4w9WgXcQ?t=30")

    assert post_calls == []
    assert len(stream_calls) == 3
    assert all(call["url"].startswith("https://93.184.216.34/") for call in stream_calls)
    assert all(call["headers"]["Host"] == "www.youtube.com" for call in stream_calls)
    assert all(init["follow_redirects"] is False for init in client_inits)
    assert "Заголовок: Как работает CPU" in result
    assert "Канал: Tech Channel" in result
    assert "Длительность: 12:34" in result
    assert "Субтитры (ru):" in result
    assert "Привет 'мир' Кэш L1 и L2" in result


def test_read_url_youtube_prefers_english_and_parses_json3(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")

    watch_html = _make_watch_html(
        {
            "videoDetails": {
                "title": "Compiler Lecture",
                "author": "CS Dept",
                "lengthSeconds": "3665",
            },
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=AbCdEf_12-3&lang=fr",
                            "languageCode": "fr",
                        },
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=AbCdEf_12-3&lang=en-US&fmt=json3",
                            "languageCode": "en-US",
                            "kind": "asr",
                        },
                    ]
                }
            },
        }
    )
    json3_body = json.dumps(
        {
            "events": [
                {"segs": [{"utf8": "\n"}]},
                {"segs": [{"utf8": "Welcome "}, {"utf8": "to lecture one."}]},
                {"segs": [{"utf8": "Let&#39;s begin."}]},
            ]
        }
    ).encode("utf-8")

    class Json3Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            if "/oembed" in url:
                return _StatusErrorResponse(url, status_code=401, body=b"Unauthorized")
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html"}
                )
            if "/api/timedtext" in url:
                assert "lang=en-US" in url
                return _StatusErrorResponse(
                    url, body=json3_body, headers={"content-type": "application/json"}
                )
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(tools.httpx, "Client", Json3Client)

    result = tools.read_url("https://m.youtube.com/watch?v=AbCdEf_12-3")

    assert "Заголовок: Compiler Lecture" in result
    assert "Канал: CS Dept" in result
    assert "Длительность: 1:01:05" in result
    assert "Субтитры (en-US):" in result
    assert "Welcome to lecture one. Let's begin." in result


def test_read_url_youtube_falls_back_to_first_track_and_srv3_xml(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")

    watch_html = _make_watch_html(
        {
            "videoDetails": {"title": "Video ES", "author": "Canal"},
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=es",
                            "languageCode": "es",
                        }
                    ]
                }
            },
        }
    )
    srv3_xml = (
        b'<?xml version="1.0" encoding="utf-8" ?>'
        b'<timedtext format="3"><body>'
        b'<p t="0" d="1000"><s>Hola </s><s>mundo</s></p>'
        b'<p t="1000" d="1000">Adios</p>'
        b"</body></timedtext>"
    )

    class Srv3Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url,
                    body=json.dumps({"title": "Video ES", "author_name": "Canal"}).encode(),
                    headers={"content-type": "application/json"},
                )
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html"}
                )
            if "/api/timedtext" in url:
                return _StatusErrorResponse(
                    url, body=srv3_xml, headers={"content-type": "application/xml"}
                )
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(tools.httpx, "Client", Srv3Client)

    result = tools.read_url("https://www.youtube.com/shorts/dQw4w9WgXcQ")

    assert "Субтитры (es):" in result
    assert "Hola mundo Adios" in result


def test_read_url_youtube_degrades_gracefully_when_watch_blocked(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")

    oembed_body = json.dumps(
        {"title": "Таймлапс Алтая", "author_name": "Nature"},
        ensure_ascii=False,
    ).encode("utf-8")

    class BlockedWatchClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url, body=oembed_body, headers={"content-type": "application/json"}
                )
            if "/watch" in url:
                return _StatusErrorResponse(url, status_code=429, body=b"Too Many Requests")
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(tools.httpx, "Client", BlockedWatchClient)

    result = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    assert "Заголовок: Таймлапс Алтая" in result
    assert "Канал: Nature" in result
    assert "недоступны" in result.lower()


def test_read_url_youtube_rejects_ssrf_caption_track_url(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")

    watch_html = _make_watch_html(
        {
            "videoDetails": {
                "title": "Safe Video",
                "author": "Safe Author",
                "shortDescription": "Normal description.",
            },
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [
                        {
                            "baseUrl": "http://127.0.0.1:6333/collections",
                            "languageCode": "ru",
                        },
                        {
                            "baseUrl": "http://169.254.169.254/latest/meta-data/",
                            "languageCode": "en",
                        },
                    ]
                }
            },
        }
    )
    requested_urls = []

    class SsrfCaptionClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            requested_urls.append(url)
            assert "127.0.0.1" not in url
            assert "169.254.169.254" not in url
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url,
                    body=json.dumps(
                        {"title": "Safe Video", "author_name": "Safe Author"}
                    ).encode(),
                    headers={"content-type": "application/json"},
                )
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html"}
                )
            raise AssertionError(f"Unexpected request to {url}")

    monkeypatch.setattr(tools.httpx, "Client", SsrfCaptionClient)

    result = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    assert len(requested_urls) == 2  # only oEmbed + watch; neither private caption URL fetched
    assert "Заголовок: Safe Video" in result
    assert "Канал: Safe Author" in result
    assert "Normal description." in result
    assert "недоступны" in result.lower()


def test_read_url_youtube_rejects_private_dns_before_fetching(monkeypatch):
    _resolve_to(monkeypatch, "127.0.0.1")
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    assert "отклонён" in result.lower()
    assert _FakeClient.responses == []


def test_read_url_youtube_respects_max_chars_and_shared_deadline(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    oembed_body = json.dumps(
        {"title": "Long Video", "author_name": "Channel"}
    ).encode("utf-8")
    watch_html = _make_watch_html(
        {
            "videoDetails": {"title": "Long Video", "author": "Channel"},
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=ru",
                            "languageCode": "ru",
                        }
                    ]
                }
            },
        }
    )
    long_xml = (
        b"<transcript><text>" + ("слово " * 200).encode("utf-8") + b"</text></transcript>"
    )

    class LongYtClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url, body=oembed_body, headers={"content-type": "application/json"}
                )
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html"}
                )
            return _StatusErrorResponse(
                url, body=long_xml, headers={"content-type": "text/xml"}
            )

    monkeypatch.setattr(tools.httpx, "Client", LongYtClient)
    result = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ", max_chars=120)
    assert len(result) <= 120
    assert result.endswith("…")

    # Shared deadline: oEmbed finishes just before budget expires, then watch & captions are skipped.
    clock = {"now": 500.0}
    seen_paths = []

    class SlowOembedResponse(_StatusErrorResponse):
        def iter_bytes(self):
            yield self._body
            clock["now"] += 6.0

    class SlowOembedClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            seen_paths.append(url)
            if "/oembed" in url:
                return SlowOembedResponse(
                    url, body=oembed_body, headers={"content-type": "application/json"}
                )
            raise AssertionError("Watch page should not be fetched after deadline expired")

    monkeypatch.setattr(tools, "READ_URL_TOTAL_TIMEOUT", 5.0)
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(tools.httpx, "Client", SlowOembedClient)

    degraded = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert len(seen_paths) == 1
    assert "Заголовок: Long Video" in degraded
    assert "недоступны" in degraded.lower()


def test_read_url_lookalike_youtube_uses_normal_direct_fetch(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools.httpx, "Client", _FakeClient)
    _FakeClient.responses.clear()

    result = tools.read_url("https://notyoutube.com/watch?v=dQw4w9WgXcQ")

    assert len(_FakeClient.responses) == 1
    assert _FakeClient.captured["headers"]["Host"] == "notyoutube.com"
    assert "/oembed" not in _FakeClient.captured["url"]
    assert "Привет мир" in result


# ---------- Direct application/json ----------


@pytest.mark.parametrize(
    "content_type",
    [
        "application/json; charset=utf-8",
        "application/problem+json",
        "application/vnd.api+json",
    ],
)
def test_read_url_direct_json_pretty_prints_and_preserves_unicode(
    monkeypatch, content_type
):
    payload = {"статус": "ok", "items": [1, 2, 3]}
    raw_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    class JsonClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=raw_json, headers={"content-type": content_type}
            )

    monkeypatch.setattr(tools.httpx, "Client", JsonClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://api.example.com/v1/status")

    assert result == json.dumps(payload, ensure_ascii=False, indent=2)
    assert '"статус": "ok"' in result
    assert JsonClient.captured["url"] == "https://93.184.216.34/v1/status"
    assert JsonClient.captured["headers"]["Host"] == "api.example.com"


def test_read_url_direct_json_malformed_falls_back_to_raw_text(monkeypatch):
    broken = b'{"broken": [1, 2'

    class BrokenJsonClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=broken, headers={"content-type": "application/json"}
            )

    monkeypatch.setattr(tools.httpx, "Client", BrokenJsonClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://api.example.com/broken.json")

    assert result == '{"broken": [1, 2'


def test_read_url_direct_json_truncates_to_max_chars(monkeypatch):
    big_json = json.dumps({"data": ["item"] * 200}).encode("utf-8")

    class BigJsonClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=big_json, headers={"content-type": "application/json"}
            )

    monkeypatch.setattr(tools.httpx, "Client", BigJsonClient)
    _resolve_to(monkeypatch, "93.184.216.34")

    result = tools.read_url("https://api.example.com/big.json", max_chars=80)

    assert len(result) <= 80
    assert result.endswith("…")


# ---------- Direct application/pdf ----------


def test_read_url_direct_pdf_extracts_via_gemini_inline_data(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    monkeypatch.setattr(tools, "GEMINI_MODEL", "gemini-3.5-flash-lite")

    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF"
    captured_stream = {}
    captured_post = {}
    client_inits = []

    class PdfGeminiClient:
        def __init__(self, *a, **kw):
            client_inits.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            captured_stream["url"] = url
            captured_stream["headers"] = kw.get("headers") or {}
            return _FakeResponse(
                url, body=pdf_bytes, headers={"content-type": "application/pdf"}
            )

        def post(self, url, *, json=None, headers=None):
            captured_post["url"] = url
            captured_post["json"] = json
            captured_post["headers"] = headers

            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"thought": True, "text": "internal thought"},
                                        {"text": "Отчёт Q4: выручка выросла на 18%."},
                                    ]
                                }
                            }
                        ]
                    }

            return R()

    monkeypatch.setattr(tools.httpx, "Client", PdfGeminiClient)

    result = tools.read_url("https://example.com/report.pdf")

    assert captured_stream["url"] == "https://93.184.216.34/report.pdf"
    assert captured_stream["headers"]["Host"] == "example.com"
    assert client_inits[0]["follow_redirects"] is False
    assert captured_post["url"].endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert captured_post["headers"]["x-goog-api-key"] == "gem-test-key"
    inline_part = captured_post["json"]["contents"][0]["parts"][1]["inline_data"]
    assert inline_part["mime_type"] == "application/pdf"
    assert base64.b64decode(inline_part["data"]) == pdf_bytes
    assert result == "Отчёт Q4: выручка выросла на 18%."
    assert "internal thought" not in result


def test_read_url_direct_pdf_prefers_local_parser_when_installed(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    pdf_bytes = b"%PDF-1.4\nlocal text\n%%EOF"

    class _FakePage:
        def extract_text(self):
            return "Локально извлечённый текст PDF"

    class _FakePdfReader:
        def __init__(self, stream):
            assert stream.read() == pdf_bytes
            self.pages = [_FakePage()]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = _FakePdfReader
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    class LocalPdfClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=pdf_bytes, headers={"content-type": "application/pdf"}
            )

        def post(self, *a, **kw):
            raise AssertionError("Gemini must not be called when local pypdf succeeds")

    monkeypatch.setattr(tools.httpx, "Client", LocalPdfClient)

    result = tools.read_url("https://example.com/local.pdf")

    assert result == "Локально извлечённый текст PDF"


def test_read_url_direct_pdf_rejects_oversized_before_gemini(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    gemini_called = []

    class HugePdfClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url,
                body=b"%PDF-1.4\n" + b"a" * (tools.READ_URL_MAX_BYTES + 1024),
                headers={"content-type": "application/pdf"},
            )

        def post(self, *a, **kw):
            gemini_called.append(1)

    monkeypatch.setattr(tools.httpx, "Client", HugePdfClient)

    result = tools.read_url("https://example.com/huge.pdf")

    assert "слишком большая" in result.lower()
    assert gemini_called == []


def test_read_url_direct_pdf_handles_unavailable_extractor(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "")
    pdf_bytes = b"%PDF-1.4\nbody\n%%EOF"

    class PdfClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=pdf_bytes, headers={"content-type": "application/pdf"}
            )

    monkeypatch.setattr(tools.httpx, "Client", PdfClient)

    result = tools.read_url("https://example.com/doc.pdf")

    assert "pdf" in result.lower()
    assert "недоступно" in result.lower()


def test_read_url_direct_pdf_rejects_invalid_magic_without_calling_gemini(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    gemini_called = []

    class BadPdfClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url,
                body=b"not a real pdf document",
                headers={"content-type": "application/pdf"},
            )

        def post(self, *a, **kw):
            gemini_called.append(1)

    monkeypatch.setattr(tools.httpx, "Client", BadPdfClient)

    result = tools.read_url("https://example.com/fake.pdf")

    assert "не является корректным pdf" in result.lower()
    assert gemini_called == []


def test_read_url_direct_pdf_respects_deadline_before_gemini(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    monkeypatch.setattr(tools, "READ_URL_TOTAL_TIMEOUT", 5.0)
    clock = {"now": 200.0}
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock["now"])
    gemini_called = []

    class SlowPdfResponse(_FakeResponse):
        def iter_bytes(self):
            yield b"%PDF-1.4\nbody\n%%EOF"
            clock["now"] += 6.0

    class SlowPdfClient(_FakeClient):
        def make_response(self, url):
            return SlowPdfResponse(
                url, headers={"content-type": "application/pdf"}
            )

        def post(self, *a, **kw):
            gemini_called.append(1)

    monkeypatch.setattr(tools.httpx, "Client", SlowPdfClient)

    result = tools.read_url("https://example.com/slow.pdf")

    assert "превышено общее время" in result.lower()
    assert gemini_called == []


def test_read_url_direct_pdf_revalidates_redirect_to_private_ip(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    gemini_called = []

    class RedirectPdfClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url,
                status_code=302,
                headers={"location": "http://127.0.0.1/secret.pdf"},
            )

        def post(self, *a, **kw):
            gemini_called.append(1)

    monkeypatch.setattr(tools.httpx, "Client", RedirectPdfClient)
    RedirectPdfClient.responses.clear()

    result = tools.read_url("https://example.com/redirect.pdf")

    assert "отклонён" in result.lower()
    assert len(RedirectPdfClient.responses) == 1
    assert gemini_called == []


def test_read_url_youtube_rejects_caption_redirect_to_private_ip(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    watch_html = _make_watch_html(
        {
            "videoDetails": {
                "title": "Redirect Video",
                "author": "Channel",
                "shortDescription": "Fallback description.",
            },
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [
                        {
                            "baseUrl": "https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&lang=ru",
                            "languageCode": "ru",
                        }
                    ]
                }
            },
        }
    )
    requested_urls = []

    class CaptionRedirectClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            requested_urls.append(url)
            assert "127.0.0.1" not in url
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url,
                    body=json.dumps({"title": "Redirect Video", "author_name": "Channel"}).encode(),
                    headers={"content-type": "application/json"},
                )
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html"}
                )
            if "/api/timedtext" in url:
                return _StatusErrorResponse(
                    url,
                    status_code=302,
                    headers={"location": "http://127.0.0.1/private-captions"},
                )
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(tools.httpx, "Client", CaptionRedirectClient)

    result = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    assert len(requested_urls) == 3  # oEmbed + watch + initial timedtext; redirect blocked
    assert "Заголовок: Redirect Video" in result
    assert "Fallback description." in result
    assert "недоступны" in result.lower()


def test_read_url_youtube_degrades_when_no_caption_tracks(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    watch_html = _make_watch_html(
        {
            "videoDetails": {
                "title": "No Subs Video",
                "author": "Creator",
                "lengthSeconds": "95",
                "shortDescription": "Video without any captions.",
            }
        }
    )

    class NoSubsClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kw):
            if "/oembed" in url:
                return _StatusErrorResponse(
                    url,
                    body=json.dumps({"title": "No Subs Video", "author_name": "Creator"}).encode(),
                    headers={"content-type": "application/json"},
                )
            if "/watch" in url:
                return _StatusErrorResponse(
                    url, body=watch_html, headers={"content-type": "text/html"}
                )
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(tools.httpx, "Client", NoSubsClient)

    result = tools.read_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    assert "Заголовок: No Subs Video" in result
    assert "Канал: Creator" in result
    assert "Длительность: 1:35" in result
    assert "Video without any captions." in result
    assert "недоступны" in result.lower()


def test_read_url_direct_pdf_trusts_content_length_before_reading_or_gemini(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    gemini_called = []
    captured = {}

    class DeclaredHugePdfClient(_FakeClient):
        def make_response(self, url):
            resp = _FakeResponse(
                url,
                body=b"%PDF-1.4\nbody",
                headers={
                    "content-type": "application/pdf",
                    "content-length": str(tools.READ_URL_MAX_BYTES * 5),
                },
            )
            captured["resp"] = resp
            return resp

        def post(self, *a, **kw):
            gemini_called.append(1)

    monkeypatch.setattr(tools.httpx, "Client", DeclaredHugePdfClient)

    result = tools.read_url("https://example.com/huge-declared.pdf")

    assert "слишком большая" in result.lower()
    assert captured["resp"].body_read is False
    assert gemini_called == []


def test_read_url_direct_pdf_falls_back_to_gemini_when_local_parser_returns_empty(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(tools, "GEMINI_API_KEY", "gem-test-key")
    pdf_bytes = b"%PDF-1.4\nscanned image only\n%%EOF"

    class _EmptyPage:
        def extract_text(self):
            return "   "

    class _EmptyPdfReader:
        def __init__(self, stream):
            self.pages = [_EmptyPage()]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = _EmptyPdfReader
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    class ScannedPdfClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=pdf_bytes, headers={"content-type": "application/pdf"}
            )

        def post(self, url, *, json=None, headers=None):
            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {
                        "candidates": [
                            {"content": {"parts": [{"text": "OCR текст из скана PDF"}]}}
                        ]
                    }

            return R()

    monkeypatch.setattr(tools.httpx, "Client", ScannedPdfClient)

    result = tools.read_url("https://example.com/scanned.pdf")

    assert result == "OCR текст из скана PDF"


def test_parse_youtube_captions_webvtt_with_html_tags_not_hijacked_by_xml():
    vtt = (
        b"WEBVTT\n"
        b"Kind: captions\n"
        b"Language: en\n\n"
        b"00:00:01.000 --> 00:00:02.000\n"
        b"intro\n\n"
        b"00:00:02.000 --> 00:00:03.000\n"
        b"use <p> and <text> tags\n\n"
        b"00:00:03.000 --> 00:00:04.000\n"
        b"end\n"
    )
    parsed = tools._parse_youtube_captions(vtt, content_type="text/vtt")
    assert parsed == "intro use and tags end"
    assert "-->" not in parsed


def test_parse_youtube_captions_strips_utf8_bom_for_json3_and_webvtt():
    bom_json3 = b"\xef\xbb\xbf" + json.dumps(
        {"events": [{"segs": [{"utf8": "Привет "}, {"utf8": "с BOM"}]}]},
        ensure_ascii=False,
    ).encode()
    assert (
        tools._parse_youtube_captions(bom_json3, content_type="text/plain")
        == "Привет с BOM"
    )

    bom_vtt = (
        b"\xef\xbb\xbfWEBVTT\n\n"
        b"00:00:00.000 --> 00:00:01.500\n"
        b"First cue\n\n"
        b"00:00:01.500 --> 00:00:03.000\n"
        b"Second cue\n"
    )
    assert (
        tools._parse_youtube_captions(bom_vtt, content_type="text/plain")
        == "First cue Second cue"
    )


def test_read_body_within_limit_ignores_non_ascii_content_length():
    resp = _FakeResponse(
        "https://example.com/x",
        body=b"hello",
        headers={"content-type": "text/plain", "content-length": "²"},
    )
    assert tools._read_body_within_limit(resp, 1024) == b"hello"


def test_read_url_direct_xml_does_not_emit_xml_parsed_as_html_warning(
    monkeypatch, recwarn
):
    _resolve_to(monkeypatch, "93.184.216.34")
    xml_body = b'<?xml version="1.0" encoding="utf-8"?><root><item>XML data</item></root>'

    class XmlClient(_FakeClient):
        def make_response(self, url):
            return _FakeResponse(
                url, body=xml_body, headers={"content-type": "application/xml"}
            )

    monkeypatch.setattr(tools.httpx, "Client", XmlClient)

    result = tools.read_url("https://example.com/feed.xml")

    assert "XML data" in result
    assert not any(
        issubclass(w.category, tools.XMLParsedAsHTMLWarning) for w in recwarn
    )
