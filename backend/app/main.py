"""FastAPI application factory."""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from app import __version__
from app.api import (
    analytics,
    health,
    images,
    monitoring,
    price,
    pricing,
    products,
    recommendations,
    search,
)
from app.config import Settings, get_settings
from app.db import create_tables, get_session_factory
from app.errors import install_exception_handlers
from app.logging_config import configure_logging
from app.ml.registry import MLRegistry

logger = logging.getLogger("app.request")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create tables and warm the ML registry on startup."""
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

    @app.middleware("http")
    async def request_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Emit one structured log line per request and tag it with an id."""
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        started = time.perf_counter()
        response: Response = await call_next(request)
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
    )

    install_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(products.router)
    app.include_router(search.router)
    app.include_router(recommendations.router)
    app.include_router(price.router)
    app.include_router(analytics.router)
    app.include_router(images.router)
    app.include_router(monitoring.router)
    app.include_router(pricing.router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"name": settings.app_name, "version": __version__, "docs": "/api/docs"}

    return app


app = create_app()
