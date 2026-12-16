"""
Характеризационные тесты berangaria/tools/web.py: rate limiter и read_url.
Сеть не трогаем — httpx.Client подменяется фейком.
"""
import ipaddress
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
