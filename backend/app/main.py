"""FastAPI application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import analytics, health, images, price, products, recommendations, search
from app.config import Settings, get_settings
from app.db import create_tables, get_session_factory
from app.errors import install_exception_handlers
from app.ml.registry import MLRegistry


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

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"name": settings.app_name, "version": __version__, "docs": "/api/docs"}

    return app


app = create_app()
