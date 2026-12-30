"""Readiness degradation tests.

Liveness must stay up while readiness reports which dependency is missing;
a missing price-model artifact makes the API unable to serve its full
contract, so readiness answers 503.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_ready_is_503_when_price_model_is_missing(engine: object, tmp_path: Path) -> None:
    settings = Settings(
        artifacts_dir=tmp_path / "no-artifacts-here",
        _env_file=None,
    )
    application = create_app(settings)
    with TestClient(application) as client:
        response = client.get("/api/health/ready")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "degraded"
        assert body["database"] == "ok"
        assert body["price_model"] == "missing"
        assert body["version"]

        # The versioned probe reports the same state.
        assert client.get("/api/v1/health/ready").status_code == 503

        # Liveness is unaffected: the process itself is healthy.
        liveness = client.get("/api/health")
        assert liveness.status_code == 200
        assert liveness.json()["status"] == "ok"


def test_ready_is_200_when_everything_is_present(client: TestClient) -> None:
    """Default fixture points at a real trained model and a live database."""
    response = client.get("/api/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["database"] == "ok"
    assert body["price_model"] == "ok"
