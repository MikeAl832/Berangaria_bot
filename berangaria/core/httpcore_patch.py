"""Workaround for httpcore HTTP-proxy tunnel connection-pool leaks.

In ``httpcore`` 1.0.9, ``AsyncTunnelHTTPConnection.handle_async_request`` and
``TunnelHTTPConnection.handle_request`` close ``self._connection`` on a non-2xx
``CONNECT`` response, but do *not* close it if ``stream.start_tls()`` fails
after ``200 Connection established``.  Because the inner HTTP/1.1 connection
has already switched to ``ACTIVE`` state for the upgraded ``CONNECT`` stream,
``is_closed()``, ``is_idle()``, ``is_available()``, and ``has_expired()`` all
return ``False`` forever.  With ``python-telegram-bot``'s small ``get_updates``
connection pool, a single failed TLS handshake through an HTTP proxy permanently
exhausts the pool and traps polling in silent ``PoolTimeout`` retries.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

_PATCH_MARKER = "_berangaria_tunnel_cleanup_patched"


def _mark_inner_connect_failed(inner: object) -> None:
    """Ensure an unestablished inner HTTPConnection reports ``is_closed()``."""
    if getattr(inner, "_connection", None) is None and hasattr(inner, "_connect_failed"):
        inner._connect_failed = True


def install_httpcore_tunnel_cleanup() -> bool:
    """Idempotently patch httpcore's sync/async proxy tunnel connections.

    Returns ``True`` when the patch is active (newly applied or already
    installed).
    """
    from httpcore._async.http_proxy import AsyncTunnelHTTPConnection
    from httpcore._sync.http_proxy import TunnelHTTPConnection
    from httpcore._synchronization import AsyncShieldCancellation

    orig_async = AsyncTunnelHTTPConnection.handle_async_request
    if not getattr(orig_async, _PATCH_MARKER, False):

        @functools.wraps(orig_async)
        async def _safe_handle_async_request(self, request):
            was_connected = self._connected
            try:
                return await orig_async(self, request)
            except BaseException:
                if not was_connected and not self._connected:
                    inner = self._connection
                    with AsyncShieldCancellation():
                        try:
                            if not inner.is_closed():
                                await inner.aclose()
                        except Exception:
                            logger.debug(
                                "Ignoring error while closing failed async proxy tunnel",
                                exc_info=True,
                            )
                        finally:
                            _mark_inner_connect_failed(inner)
                raise

        setattr(_safe_handle_async_request, _PATCH_MARKER, True)
        AsyncTunnelHTTPConnection.handle_async_request = _safe_handle_async_request  # type: ignore[method-assign]

    orig_sync = TunnelHTTPConnection.handle_request
    if not getattr(orig_sync, _PATCH_MARKER, False):

        @functools.wraps(orig_sync)
        def _safe_handle_request(self, request):
            was_connected = self._connected
            try:
                return orig_sync(self, request)
            except BaseException:
                if not was_connected and not self._connected:
                    inner = self._connection
                    try:
                        if not inner.is_closed():
                            inner.close()
                    except Exception:
                        logger.debug(
                            "Ignoring error while closing failed sync proxy tunnel",
                            exc_info=True,
                        )
                    finally:
                        _mark_inner_connect_failed(inner)
                raise

        setattr(_safe_handle_request, _PATCH_MARKER, True)
        TunnelHTTPConnection.handle_request = _safe_handle_request  # type: ignore[method-assign]

    return True
