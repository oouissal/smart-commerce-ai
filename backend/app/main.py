"""FastAPI application factory."""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.body_limit import RequestBodyLimitMiddleware
from starlette.responses import Response

from app import __version__
from app.api import (
    analytics,
    benchmark,
    health,
    images,
    monitoring,
    price,
    pricing,
    products,
    recommendations,
    search,
)
from app.auth import require_api_key
from app.config import Settings, get_settings
from app.db import create_tables, get_session_factory
from app.errors import ERROR_ENVELOPE_SCHEMA, error_envelope, install_exception_handlers
from app.logging_config import configure_logging
from app.middleware import BodySizeLimitMiddleware, RateLimitMiddleware
from app.ml.registry import MLRegistry

logger = logging.getLogger("app.request")

#: The public API routers, mounted twice: documented ``/api/v1`` and the
#: legacy ``/api/*`` alias kept for backward compatibility.
_API_ROUTERS = (
    products.router,
    search.router,
    recommendations.router,
    price.router,
    analytics.router,
    images.router,
    monitoring.router,
    pricing.router,
    benchmark.router,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepare storage and warm the ML registry on startup.

    ``create_tables()`` (SQLAlchemy ``create_all``) runs only outside
    production: there the schema is owned exclusively by Alembic migrations
    and ``create_all`` must never silently create tables.
    """
    settings: Settings = app.state.settings
    if settings.environment != "production":
        create_tables()
    registry: MLRegistry = app.state.ml
    session = get_session_factory()()
    try:
        registry.refresh(session)
    finally:
        session.close()
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.ml = MLRegistry(settings)
    # Build the image encoder eagerly: an explicitly configured but
    # unavailable backend (SCA_IMAGE_BACKEND=clip without the optional
    # dependencies) fails at startup instead of on the first visual search.
    # "auto" and "histogram" never raise — they fall back with a log line.
    app.state.ml.warmup_encoder()

    # -- middleware --------------------------------------------------------
    # Starlette: last added runs outermost. Intended order (outermost first):
    #   CORS -> request logging -> rate limit -> declared-CL precheck ->
    #   streamed body limit -> routes.
    # CORS is outermost so every response produced *inside* the stack (429,
    # 413, 4xx envelopes) carries CORS headers, and preflights short-circuit
    # before consuming rate budget. Unhandled 500s are a special case:
    # Starlette's ServerErrorMiddleware renders them *outside* every user
    # middleware, so the request-logging middleware converts exceptions to
    # the JSON envelope itself — keeping 500s inside the CORS layer (browser
    # clients can read the body) and guaranteeing one log line per request.
    # Logging sits outside the limiters so rejected requests are still
    # logged.
    # Streamed/chunked bodies are counted by Starlette's built-in limiter;
    # the declared Content-Length precheck sits outside it so every endpoint
    # (even ones that never read the body) answers 413 with our envelope.
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_size=settings.max_upload_bytes,
    )
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=settings.max_upload_bytes,
    )
    app.add_middleware(
        RateLimitMiddleware,
        per_minute=settings.rate_limit_per_minute,
        enabled=settings.rate_limit_enabled,
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Emit one structured log line per request and tag it with an id.

        Unexpected exceptions are converted to the JSON error envelope here —
        inside the CORS layer — so 500 responses still carry CORS headers and
        are logged with their duration and correlation id. The last-resort
        handler in :mod:`app.errors` remains as a safety net for failures
        raised outside this middleware.
        """
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response: Response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.exception(
                "%s %s -> 500",
                request.method,
                request.url.path,
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "duration_ms": duration_ms,
                },
            )
            return JSONResponse(
                status_code=500,
                content=error_envelope("internal_error", "An unexpected internal error occurred"),
                headers={"X-Request-ID": request_id},
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    install_exception_handlers(app)

    # -- routes ------------------------------------------------------------
    # Health probes stay unauthenticated so orchestrators can poll them.
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(health.router, prefix="/api", include_in_schema=False)

    # Documented, versioned API. The API key is enforced only when
    # ``SCA_API_KEY`` is configured (see app.auth.require_api_key).
    for router in _API_ROUTERS:
        app.include_router(router, prefix="/api/v1", dependencies=[Depends(require_api_key)])

    # Legacy alias: identical behaviour, hidden from the OpenAPI document.
    for router in _API_ROUTERS:
        app.include_router(
            router,
            prefix="/api",
            dependencies=[Depends(require_api_key)],
            include_in_schema=False,
        )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"name": settings.app_name, "version": __version__, "docs": "/api/docs"}

    # -- OpenAPI -----------------------------------------------------------
    # Advertise the shared error envelope: every documented operation links
    # to ``ErrorEnvelope`` via its ``responses`` entries, so the component
    # must exist in the generated document.
    base_openapi: Callable[[], dict] = app.openapi

    def custom_openapi() -> dict:
        if app.openapi_schema:
            return app.openapi_schema
        schema = base_openapi()
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        components.setdefault("ErrorEnvelope", ERROR_ENVELOPE_SCHEMA)
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]

    return app


app = create_app()
