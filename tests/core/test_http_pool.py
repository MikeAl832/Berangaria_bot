"""Unit tests for shared upstream HTTP connection pools."""

from __future__ import annotations

import asyncio
import importlib.util
import threading
import weakref

import httpx
import pytest

from berangaria.core import decisions, http_pool, httpcore_patch
from berangaria.memory import pipeline as memory_pipeline


@pytest.fixture(autouse=True)
def _clean_http_pools():
    """Keep async and sync pools isolated between tests."""
    http_pool.close_all_sync_clients()
    asyncio.run(http_pool.close_all_async_clients())
    yield
    http_pool.close_all_sync_clients()
    asyncio.run(http_pool.close_all_async_clients())


def _attach_mock_transport(client: httpx.AsyncClient, handler) -> None:
    """Route all requests on a real pooled AsyncClient through MockTransport."""
    client._mounts.clear()
    client._transport = httpx.MockTransport(handler)


def test_async_pool_reuses_client_for_same_loop_and_name():
    async def _run():
        c1 = http_pool.get_async_client("gemini")
        c2 = http_pool.get_async_client("gemini")
        c_other = http_pool.get_async_client(
            "custom",
            follow_redirects=True,
            limits=httpx.Limits(max_connections=12, max_keepalive_connections=4),
        )

        assert c1 is c2
        assert c1 is not c_other
        assert isinstance(c1, httpx.AsyncClient)
        assert c1.is_closed is False
        assert c1.follow_redirects is False
        assert c1._trust_env is True
        assert c_other.follow_redirects is True
        assert c_other._transport._pool._max_connections == 12
        assert c_other._transport._pool._max_keepalive_connections == 4

    asyncio.run(_run())


def test_async_pool_creates_fresh_client_across_event_loops_and_evicts_closed_loops():
    seen_clients: list[httpx.AsyncClient] = []

    async def _grab():
        client = http_pool.get_async_client("gemini")
        seen_clients.append(client)
        return client

    c1 = asyncio.run(_grab())
    c2 = asyncio.run(_grab())

    assert c1 is not c2
    assert c2.is_closed is False
    # Stale entry from the closed first loop was pruned on the second loop's miss.
    assert len(http_pool._async_clients) == 1


def test_async_pool_never_returns_stale_entry_if_loop_id_is_reused():
    async def _run():
        loop = asyncio.get_running_loop()
        stale_client = httpx.AsyncClient()
        dummy_owner = type("_DummyLoop", (), {})()
        stale_ref = weakref.ref(dummy_owner)
        del dummy_owner  # weakref now resolves to None, simulating GC'd loop at same id

        http_pool._async_clients[(id(loop), "gemini")] = http_pool._AsyncPoolEntry(
            loop_ref=stale_ref,
            client=stale_client,
        )
        try:
            fresh = http_pool.get_async_client("gemini")
            assert fresh is not stale_client
            assert fresh.is_closed is False
        finally:
            await stale_client.aclose()

    asyncio.run(_run())


def test_async_pool_recreates_after_close_all_and_manual_aclose():
    async def _run():
        c1 = http_pool.get_async_client("deepseek")
        await http_pool.close_all_async_clients()
        assert c1.is_closed is True
        # Second close is a clean idempotent no-op.
        await http_pool.close_all_async_clients()

        c2 = http_pool.get_async_client("deepseek")
        assert c2 is not c1
        assert c2.is_closed is False

        await c2.aclose()
        c3 = http_pool.get_async_client("deepseek")
        assert c3 is not c2
        assert c3.is_closed is False

    asyncio.run(_run())


def test_sync_pool_shares_client_across_threads_and_recreates_after_close_all():
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    results: list[httpx.Client] = []
    lock = threading.Lock()

    def _worker():
        barrier.wait()
        client = http_pool.get_sync_client("shared")
        with lock:
            results.append(client)

    threads = [threading.Thread(target=_worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(results) == num_threads
    assert len({id(c) for c in results}) == 1
    first = results[0]
    assert first.is_closed is False
    assert first._trust_env is True

    other = http_pool.get_sync_client("other", follow_redirects=True)
    assert other is not first
    assert other.follow_redirects is True

    http_pool.close_all_sync_clients()
    assert first.is_closed is True
    assert other.is_closed is True
    # Idempotent repeat close.
    http_pool.close_all_sync_clients()

    recreated = http_pool.get_sync_client("shared")
    assert recreated is not first
    assert recreated.is_closed is False

    recreated.close()
    after_manual_close = http_pool.get_sync_client("shared")
    assert after_manual_close is not recreated
    assert after_manual_close.is_closed is False


def test_http2_enabled_when_h2_importable_and_falls_back_when_absent(monkeypatch):
    has_h2 = importlib.util.find_spec("h2") is not None

    async def _check(expected_http2: bool):
        async_client = http_pool.get_async_client("h2_check")
        sync_client = http_pool.get_sync_client("h2_check")
        assert async_client._transport._pool._http2 is expected_http2
        assert sync_client._transport._pool._http2 is expected_http2

    asyncio.run(_check(has_h2))

    # Simulate an environment without optional `h2` installed.
    http_pool.close_all_sync_clients()
    asyncio.run(http_pool.close_all_async_clients())

    real_find_spec = importlib.util.find_spec

    def _missing_h2(name: str, package: str | None = None):
        if name == "h2":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(http_pool.importlib.util, "find_spec", _missing_h2)
    asyncio.run(_check(False))


def test_http2_import_error_during_client_build_falls_back_to_http1(monkeypatch):
    calls: list[bool] = []

    class _FakeClient:
        def __init__(self, **kwargs):
            calls.append(kwargs["http2"])
            if kwargs["http2"]:
                raise ImportError("broken h2 install")
            self.http2 = kwargs["http2"]
            self.trust_env = kwargs["trust_env"]

    monkeypatch.setattr(http_pool, "_http2_available", lambda: True)
    client = http_pool._build_client(
        _FakeClient,  # type: ignore[arg-type]
        follow_redirects=False,
        limits=None,
    )
    assert calls == [True, False]
    assert client.http2 is False
    assert client.trust_env is True


def test_tunnel_cleanup_patch_is_installed_on_pool_creation():
    from httpcore._async.http_proxy import AsyncTunnelHTTPConnection
    from httpcore._sync.http_proxy import TunnelHTTPConnection

    client = http_pool.get_sync_client("patch_check")
    assert client._trust_env is True
    assert getattr(
        AsyncTunnelHTTPConnection.handle_async_request,
        httpcore_patch._PATCH_MARKER,
        False,
    ) is True
    assert getattr(
        TunnelHTTPConnection.handle_request,
        httpcore_patch._PATCH_MARKER,
        False,
    ) is True


def test_monkeypatched_httpx_clients_are_not_cached(monkeypatch):
    class _FakeAsync:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeSync:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsync)
    monkeypatch.setattr(httpx, "Client", _FakeSync)

    assert http_pool.is_async_client_patched() is True
    assert http_pool.is_sync_client_patched() is True

    async def _run():
        a1 = http_pool.get_async_client("x")
        a2 = http_pool.get_async_client("x")
        assert isinstance(a1, _FakeAsync)
        assert a1 is not a2
        assert http_pool._async_clients == {}

    asyncio.run(_run())

    s1 = http_pool.get_sync_client("x")
    s2 = http_pool.get_sync_client("x")
    assert isinstance(s1, _FakeSync)
    assert s1 is not s2
    assert http_pool._sync_clients == {}


def test_decisions_and_pipeline_reuse_pooled_clients_across_calls(monkeypatch):
    monkeypatch.setattr(decisions, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(decisions, "GEMINI_DECISION_MODEL", "gemini-decision-1")
    monkeypatch.setattr(memory_pipeline, "DEEPSEEK_API_KEY", "test-deepseek-key")

    async def _run():
        # Pre-fetch pooled clients on this loop and attach MockTransports.
        gemini_client = http_pool.get_async_client("gemini")
        deepseek_client = http_pool.get_async_client("deepseek")

        gemini_timeouts: list[dict | None] = []
        deepseek_timeouts: list[dict | None] = []

        def _gemini_handler(request: httpx.Request) -> httpx.Response:
            gemini_timeouts.append(request.extensions.get("timeout"))
            return httpx.Response(
                200,
                json={
                    "answers": {"q": {"type": "noul", "noul": 0.85, "confidence": 0.85}},
                    "usage": {"total_input_tokens": 11},
                },
            )

        def _deepseek_handler(request: httpx.Request) -> httpx.Response:
            deepseek_timeouts.append(request.extensions.get("timeout"))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"candidates": []}'},
                        }
                    ]
                },
            )

        _attach_mock_transport(gemini_client, _gemini_handler)
        _attach_mock_transport(deepseek_client, _deepseek_handler)

        r1 = await decisions.evaluate_decisions(
            input_text="first",
            questions={"q": decisions.noul_question("ok?")},
            timeout=1.5,
        )
        r2 = await decisions.evaluate_decisions(
            input_text="second",
            questions={"q": decisions.noul_question("ok?")},
            timeout=4.25,
        )

        assert r1.answers["q"].probability == pytest.approx(0.85)
        assert r2.answers["q"].probability == pytest.approx(0.85)
        assert http_pool.get_async_client("gemini") is gemini_client
        assert gemini_client.is_closed is False
        assert len(gemini_timeouts) == 2
        assert gemini_timeouts[0]["read"] == pytest.approx(1.5)
        assert gemini_timeouts[1]["read"] == pytest.approx(4.25)

        d1 = await memory_pipeline._deepseek_json(
            system="sys", user="u1", max_tokens=100
        )
        d2 = await memory_pipeline._deepseek_json(
            system="sys", user="u2", max_tokens=100
        )

        assert d1 == {"candidates": []}
        assert d2 == {"candidates": []}
        assert http_pool.get_async_client("deepseek") is deepseek_client
        assert deepseek_client.is_closed is False
        assert len(deepseek_timeouts) == 2
        assert deepseek_timeouts[0]["read"] == pytest.approx(30.0)
        assert deepseek_timeouts[1]["read"] == pytest.approx(30.0)

    asyncio.run(_run())
