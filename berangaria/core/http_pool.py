"""Shared HTTP connection pools for trusted upstream APIs.

This module maintains:

- Loop-bound :class:`httpx.AsyncClient` instances keyed by ``(id(loop), name)``
  with a :mod:`weakref` to the owning event loop so dead or closed loops (for
  example repeated ``asyncio.run()`` invocations in tests) never leak stale
  clients or raise ``RuntimeError: Event loop is closed``.
- Thread-safe :class:`httpx.Client` instances keyed by ``name`` behind a
  :class:`threading.Lock`.

HTTP/2 multiplexing is enabled automatically when the optional ``h2`` package
is importable; otherwise the pool falls back transparently to HTTP/1.1
keep-alive pooling without raising an import error. Environment proxy settings
(``trust_env=True``) are preserved, and
:func:`berangaria.core.httpcore_patch.install_httpcore_tunnel_cleanup` is
applied lazily before the first pooled client is created so failed TLS
handshakes through HTTP proxies cannot exhaust pool slots.

Security boundary
-----------------
**NEVER** use this pool for ``berangaria/tools/web.py``'s SSRF-hardened
DNS-pinned client (``_direct_read_url``). Fetching untrusted user or model URLs
requires an isolated per-request client with DNS-pinned IP connections,
explicit ``Host`` / ``sni_hostname`` overrides, ``follow_redirects=False``, and
per-hop redirect revalidation so connections to untrusted hosts are never
pooled or reused across requests.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import threading
import weakref
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx

from berangaria.core.httpcore_patch import install_httpcore_tunnel_cleanup

logger = logging.getLogger(__name__)

DEFAULT_LIMITS = httpx.Limits(
    max_connections=100,
    max_keepalive_connections=20,
    keepalive_expiry=30.0,
)
DEFAULT_TIMEOUT = httpx.Timeout(30.0)

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_SYNC_CLIENT = httpx.Client

_ClientT = TypeVar("_ClientT", httpx.AsyncClient, httpx.Client)


@dataclass(frozen=True)
class _AsyncPoolEntry:
    loop_ref: weakref.ref[asyncio.AbstractEventLoop]
    client: httpx.AsyncClient


_async_lock = threading.Lock()
_async_clients: dict[tuple[int, str], _AsyncPoolEntry] = {}

_sync_lock = threading.Lock()
_sync_clients: dict[str, httpx.Client] = {}

_tunnel_cleanup_lock = threading.Lock()
_tunnel_cleanup_installed = False


def _http2_available() -> bool:
    """Return ``True`` when the optional ``h2`` dependency can be imported."""
    try:
        return importlib.util.find_spec("h2") is not None
    except (ImportError, ValueError):
        return False


def _ensure_tunnel_cleanup() -> None:
    """Idempotently install the httpcore proxy-tunnel leak patch once."""
    global _tunnel_cleanup_installed
    if _tunnel_cleanup_installed:
        return
    with _tunnel_cleanup_lock:
        if _tunnel_cleanup_installed:
            return
        try:
            install_httpcore_tunnel_cleanup()
        except Exception:
            logger.debug(
                "Could not install httpcore tunnel cleanup patch",
                exc_info=True,
            )
        _tunnel_cleanup_installed = True


def is_async_client_patched(httpx_module: Any = httpx) -> bool:
    """Return ``True`` when ``httpx.AsyncClient`` is monkeypatched (e.g. in tests)."""
    return httpx_module.AsyncClient is not _REAL_ASYNC_CLIENT


def is_sync_client_patched(httpx_module: Any = httpx) -> bool:
    """Return ``True`` when ``httpx.Client`` is monkeypatched (e.g. in tests)."""
    return httpx_module.Client is not _REAL_SYNC_CLIENT


def _build_client(
    client_cls: type[_ClientT],
    *,
    follow_redirects: bool,
    limits: httpx.Limits | None,
) -> _ClientT:
    effective_limits = limits if limits is not None else DEFAULT_LIMITS
    use_http2 = _http2_available()
    try:
        return client_cls(
            http2=use_http2,
            follow_redirects=follow_redirects,
            limits=effective_limits,
            timeout=DEFAULT_TIMEOUT,
            trust_env=True,
        )
    except ImportError:
        if not use_http2:
            raise
        logger.warning(
            "Optional 'h2' package failed to load; falling back to HTTP/1.1 pooling"
        )
        return client_cls(
            http2=False,
            follow_redirects=follow_redirects,
            limits=effective_limits,
            timeout=DEFAULT_TIMEOUT,
            trust_env=True,
        )


def _prune_stale_async_entries_locked() -> None:
    """Drop entries bound to GC'd/closed loops or closed clients. Caller holds ``_async_lock``."""
    stale_keys = [
        key
        for key, entry in _async_clients.items()
        if (loop := entry.loop_ref()) is None
        or loop.is_closed()
        or entry.client.is_closed
    ]
    for key in stale_keys:
        _async_clients.pop(key, None)


def get_async_client(
    name: str = "default",
    *,
    follow_redirects: bool = False,
    limits: httpx.Limits | None = None,
) -> httpx.AsyncClient:
    """Return a shared :class:`httpx.AsyncClient` bound to the running event loop.

    The pool is keyed by ``(id(loop), name)`` and verified against a weakref to
    the owning event loop plus ``client.is_closed``. Callers should pass
    per-request ``timeout=...`` on each call rather than mutating client state.
    ``follow_redirects`` and ``limits`` apply when a named client is created.
    """
    loop = asyncio.get_running_loop()
    if is_async_client_patched():
        return _build_client(
            httpx.AsyncClient,
            follow_redirects=follow_redirects,
            limits=limits,
        )

    _ensure_tunnel_cleanup()
    key = (id(loop), name)
    with _async_lock:
        entry = _async_clients.get(key)
        if entry is not None:
            owner_loop = entry.loop_ref()
            if (
                owner_loop is loop
                and not loop.is_closed()
                and not entry.client.is_closed
            ):
                return entry.client

        _prune_stale_async_entries_locked()
        client = _build_client(
            _REAL_ASYNC_CLIENT,
            follow_redirects=follow_redirects,
            limits=limits,
        )
        _async_clients[key] = _AsyncPoolEntry(
            loop_ref=weakref.ref(loop),
            client=client,
        )
        return client


def get_sync_client(
    name: str = "default",
    *,
    follow_redirects: bool = False,
    limits: httpx.Limits | None = None,
) -> httpx.Client:
    """Return a thread-safe shared :class:`httpx.Client` for the given pool ``name``."""
    if is_sync_client_patched():
        return _build_client(
            httpx.Client,
            follow_redirects=follow_redirects,
            limits=limits,
        )

    _ensure_tunnel_cleanup()
    with _sync_lock:
        client = _sync_clients.get(name)
        if client is not None and not client.is_closed:
            return client

        client = _build_client(
            _REAL_SYNC_CLIENT,
            follow_redirects=follow_redirects,
            limits=limits,
        )
        _sync_clients[name] = client
        return client


async def close_all_async_clients() -> None:
    """Close and evict every pooled :class:`httpx.AsyncClient`."""
    with _async_lock:
        entries = list(_async_clients.values())
        _async_clients.clear()

    for entry in entries:
        if entry.client.is_closed:
            continue
        try:
            await entry.client.aclose()
        except Exception:
            logger.debug(
                "Ignoring error while closing pooled AsyncClient",
                exc_info=True,
            )


def close_all_sync_clients() -> None:
    """Close and evict every pooled :class:`httpx.Client`."""
    with _sync_lock:
        clients = list(_sync_clients.values())
        _sync_clients.clear()

    for client in clients:
        if client.is_closed:
            continue
        try:
            client.close()
        except Exception:
            logger.debug(
                "Ignoring error while closing pooled sync Client",
                exc_info=True,
            )
