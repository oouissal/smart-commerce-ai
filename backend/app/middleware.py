"""HTTP middleware: request-body size limits and per-IP rate limiting.

Both components are plain ASGI middlewares so they wrap the whole routing
stack, run before any endpoint code, and short-circuit with the platform's
standard error envelope.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Iterable

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.errors import RateLimitedError, error_envelope

#: Paths that are never rate limited: liveness/readiness probes (orchestrators
#: poll them constantly), the interactive docs and the service root. Covers
#: both the versioned (``/api/v1/health``) and legacy (``/api/health``)
#: mounts; ``/api/health`` also prefixes ``/api/health/ready``.
RATE_LIMIT_EXEMPT_PREFIXES: tuple[str, ...] = (
    "/api/health",
    "/api/v1/health",
    "/api/docs",
    "/api/openapi.json",
)

_SLIDING_WINDOW_SECONDS = 60.0


class BodySizeLimitMiddleware:
    """Refuse requests whose declared ``Content-Length`` exceeds the cap.

    The precheck runs before routing and before a single body byte is read,
    and answers with the platform's 413 error envelope (with size/limit
    details), which keeps the response consistent for *every* endpoint —
    including ones that never read the request body.

    Streamed bodies (chunked encoding, absent or lying Content-Length) are
    counted by Starlette's built-in ``RequestBodyLimitMiddleware``, which
    this middleware wraps; its ``_RequestBodyTooLarge`` HTTPException(413)
    surfaces through FastAPI's body parsing and is rendered as the same
    envelope by the ``payload_too_large`` mapping in ``app.errors``.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        declared = _content_length(scope)
        if declared is not None and declared > self.max_bytes:
            response = JSONResponse(
                status_code=413,
                content=error_envelope(
                    "payload_too_large",
                    f"Request body exceeds the {self.max_bytes} byte limit",
                    {"size": declared, "limit": self.max_bytes},
                ),
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


class RateLimitMiddleware:
    """Fixed-window-per-minute request limit per client IP (in-process).

    A sliding window of request timestamps is kept per client address; once a
    client reaches ``per_minute`` requests inside 60 seconds the request is
    rejected with 429, the standard error envelope and a ``Retry-After``
    header. State is process-local: with multiple workers each process
    enforces the limit independently (documented limitation for this
    deployment size).
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        per_minute: int,
        enabled: bool = True,
        exempt_prefixes: Iterable[str] = RATE_LIMIT_EXEMPT_PREFIXES,
    ) -> None:
        self.app = app
        self.per_minute = per_minute
        self.enabled = enabled
        self.exempt_prefixes = tuple(exempt_prefixes)
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.enabled or scope["type"] != "http" or self.per_minute <= 0:
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        if path == "/" or any(path.startswith(p) for p in self.exempt_prefixes):
            await self.app(scope, receive, send)
            return

        client = scope.get("client") or ("unknown", 0)
        address = str(client[0])
        now = time.monotonic()

        with self._lock:
            window = self._hits.setdefault(address, deque())
            cutoff = now - _SLIDING_WINDOW_SECONDS
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self.per_minute:
                retry_after = max(1, math.ceil(_SLIDING_WINDOW_SECONDS - (now - window[0])))
                rejected = True
            else:
                window.append(now)
                rejected = False

        if rejected:
            error = RateLimitedError(
                "Too many requests, slow down",
                details={"limit_per_minute": self.per_minute},
            )
            response = JSONResponse(
                status_code=error.status_code,
                content=error_envelope(error.code, error.message, error.details),
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def _content_length(scope: Scope) -> int | None:
    """Return the declared Content-Length header, if present and numeric."""
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None
