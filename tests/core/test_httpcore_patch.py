"""Regression tests for httpcore HTTP-proxy tunnel connection-pool leak."""

from __future__ import annotations

import asyncio

import httpcore
import pytest
from httpcore._backends.base import (
    AsyncNetworkBackend,
    AsyncNetworkStream,
    NetworkBackend,
    NetworkStream,
)

from berangaria.core.httpcore_patch import install_httpcore_tunnel_cleanup


class _FakeAsyncTunnelStream(AsyncNetworkStream):
    """Simulates HTTP proxy CONNECT 200 followed by configurable start_tls."""

    def __init__(self, *, fail_tls_exc: BaseException | None) -> None:
        self._fail_tls_exc = fail_tls_exc
        self._tls_started = False
        self._read_chunks = [
            b"HTTP/1.1 200 Connection established\r\n\r\n",
        ]
        self.closed = False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if self._read_chunks:
            return self._read_chunks.pop(0)
        return b""

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        return None

    async def aclose(self) -> None:
        self.closed = True

    async def start_tls(
        self,
        ssl_context,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> AsyncNetworkStream:
        if self._fail_tls_exc is not None:
            raise self._fail_tls_exc
        self._tls_started = True
        self._read_chunks.append(
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
        )
        return self

    def get_extra_info(self, info: str):
        if info == "is_readable":
            return False
        return None


class _FakeAsyncBackend(AsyncNetworkBackend):
    def __init__(self, outcomes: list[BaseException | None]) -> None:
        self._outcomes = list(outcomes)
        self.streams: list[_FakeAsyncTunnelStream] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        exc = self._outcomes.pop(0) if self._outcomes else None
        stream = _FakeAsyncTunnelStream(fail_tls_exc=exc)
        self.streams.append(stream)
        return stream

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise NotImplementedError

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class _FakeSyncTunnelStream(NetworkStream):
    def __init__(self, *, fail_tls_exc: BaseException | None) -> None:
        self._fail_tls_exc = fail_tls_exc
        self._read_chunks = [
            b"HTTP/1.1 200 Connection established\r\n\r\n",
        ]
        self.closed = False

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if self._read_chunks:
            return self._read_chunks.pop(0)
        return b""

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    def start_tls(
        self,
        ssl_context,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> NetworkStream:
        if self._fail_tls_exc is not None:
            raise self._fail_tls_exc
        self._read_chunks.append(
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
        )
        return self

    def get_extra_info(self, info: str):
        if info == "is_readable":
            return False
        return None


class _FakeSyncBackend(NetworkBackend):
    def __init__(self, outcomes: list[BaseException | None]) -> None:
        self._outcomes = list(outcomes)
        self.streams: list[_FakeSyncTunnelStream] = []

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        exc = self._outcomes.pop(0) if self._outcomes else None
        stream = _FakeSyncTunnelStream(fail_tls_exc=exc)
        self.streams.append(stream)
        return stream

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise NotImplementedError

    def sleep(self, seconds: float) -> None:
        return None


def test_async_proxy_tunnel_start_tls_connect_error_does_not_leak_pool_slot():
    """Reproduces the exact 1/1 pool exhaustion after CONNECT 200 + start_tls ConnectError."""
    assert install_httpcore_tunnel_cleanup() is True
    # Idempotency check.
    assert install_httpcore_tunnel_cleanup() is True

    async def _run():
        backend = _FakeAsyncBackend([httpcore.ConnectError("tls blip"), None])
        async with httpcore.AsyncHTTPProxy(
            proxy_url="http://127.0.0.1:10809",
            max_connections=1,
            network_backend=backend,
        ) as proxy:
            with pytest.raises(httpcore.ConnectError, match="tls blip"):
                await proxy.request(
                    "GET",
                    "https://api.telegram.org/botTEST/getUpdates",
                    extensions={"timeout": {"pool": 0.2}},
                )

            # Failed tunnel stream must be closed and evicted from the pool.
            assert backend.streams[0].closed is True
            assert proxy.connections == []

            # Next request must reuse the freed slot immediately (no PoolTimeout).
            resp = await proxy.request(
                "GET",
                "https://api.telegram.org/botTEST/getUpdates",
                extensions={"timeout": {"pool": 0.2}},
            )
            assert resp.status == 200
            assert resp.content == b"ok"

    asyncio.run(_run())


def test_async_proxy_tunnel_start_tls_cancellation_does_not_leak_pool_slot():
    assert install_httpcore_tunnel_cleanup() is True

    async def _run():
        backend = _FakeAsyncBackend([asyncio.CancelledError(), None])
        async with httpcore.AsyncHTTPProxy(
            proxy_url="http://127.0.0.1:10809",
            max_connections=1,
            network_backend=backend,
        ) as proxy:
            with pytest.raises(asyncio.CancelledError):
                await proxy.request(
                    "GET",
                    "https://api.telegram.org/botTEST/getUpdates",
                    extensions={"timeout": {"pool": 0.2}},
                )

            assert backend.streams[0].closed is True
            assert proxy.connections == []

            resp = await proxy.request(
                "GET",
                "https://api.telegram.org/botTEST/getUpdates",
                extensions={"timeout": {"pool": 0.2}},
            )
            assert resp.status == 200

    asyncio.run(_run())


def test_sync_proxy_tunnel_start_tls_error_does_not_leak_pool_slot():
    assert install_httpcore_tunnel_cleanup() is True

    backend = _FakeSyncBackend([httpcore.ConnectError("sync tls blip"), None])
    with httpcore.HTTPProxy(
        proxy_url="http://127.0.0.1:10809",
        max_connections=1,
        network_backend=backend,
    ) as proxy:
        with pytest.raises(httpcore.ConnectError, match="sync tls blip"):
            proxy.request(
                "GET",
                "https://api.telegram.org/botTEST/getUpdates",
                extensions={"timeout": {"pool": 0.2}},
            )

        assert backend.streams[0].closed is True
        assert proxy.connections == []

        resp = proxy.request(
            "GET",
            "https://api.telegram.org/botTEST/getUpdates",
            extensions={"timeout": {"pool": 0.2}},
        )
        assert resp.status == 200
        assert resp.content == b"ok"
