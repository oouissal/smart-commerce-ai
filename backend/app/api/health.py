"""Health and readiness endpoints."""

from fastapi import APIRouter, Response, status

from app import __version__
from app.config import get_settings
from app.db import get_engine
from app.deps import DBSession

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness probe: the process is up."""
    return {"status": "ok", "version": __version__}


@router.get("/health/ready")
def ready(session: DBSession, response: Response) -> dict[str, object]:
    """Readiness probe: database reachable and ML artifacts present."""
    settings = get_settings()
    db_ok = True
    try:
        get_engine().connect().close()
    except Exception:  # pragma: no cover - reported, never raised
        db_ok = False

    price_model_ok = settings.price_model_path.is_file()
    response.status_code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    session.get_bind()
    return {
        "status": "ready" if db_ok else "degraded",
        "database": "ok" if db_ok else "error",
        "price_model": "ok" if price_model_ok else "missing",
        "version": __version__,
    }
