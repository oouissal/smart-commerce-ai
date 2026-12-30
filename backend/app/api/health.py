"""Health and readiness endpoints."""

from fastapi import APIRouter, Request, Response, status

from app import __version__
from app.config import Settings
from app.db import get_engine

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def health() -> dict[str, str]:
    """Liveness probe: the process is up."""
    return {"status": "ok", "version": __version__}


@router.get("/ready")
def ready(request: Request, response: Response) -> dict[str, object]:
    """Readiness probe: database reachable and ML artifacts present.

    Returns 503 when the database is unreachable *or* the price-model
    artifact is missing — either way the API cannot serve its full contract,
    so an orchestrator should not route traffic here yet.
    """
    # The app instance's settings, not the process-global cache: tests point
    # individual apps at isolated artifact directories.
    settings: Settings = request.app.state.settings
    db_ok = True
    try:
        get_engine().connect().close()
    except Exception:  # pragma: no cover - reported, never raised
        db_ok = False

    price_model_ok = settings.price_model_path.is_file()
    ready_ok = db_ok and price_model_ok
    response.status_code = status.HTTP_200_OK if ready_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if ready_ok else "degraded",
        "database": "ok" if db_ok else "error",
        "price_model": "ok" if price_model_ok else "missing",
        "version": __version__,
    }
