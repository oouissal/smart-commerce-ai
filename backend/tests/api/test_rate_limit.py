"""Per-IP rate limiting tests (in-process sliding window)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from app.config import Settings
from app.errors import RateLimitedError
from app.main import create_app

LIMIT = 5


@pytest.fixture()
def limited_client(engine: object, shared_artifacts: Path) -> Iterator[TestClient]:
    """Client whose app allows only 5 requests per minute."""
    settings = Settings(
        rate_limit_per_minute=LIMIT,
        artifacts_dir=shared_artifacts,
        _env_file=None,
    )
    application = create_app(settings)
    with TestClient(application) as client:
        yield client


def _hit(client: TestClient, path: str = "/api/v1/products") -> Response:
    return client.get(path)


def test_requests_under_the_limit_pass(limited_client: TestClient) -> None:
    for _ in range(LIMIT):
        assert _hit(limited_client).status_code == 200


def test_over_limit_returns_429_envelope(limited_client: TestClient) -> None:
    for _ in range(LIMIT):
        _hit(limited_client)
    response = _hit(limited_client)
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["code"] == RateLimitedError.code
    assert error["details"]["limit_per_minute"] == LIMIT


def test_429_carries_retry_after(limited_client: TestClient) -> None:
    for _ in range(LIMIT + 1):
        _hit(limited_client)
    response = _hit(limited_client)
    assert response.status_code == 429
    retry_after = int(response.headers["Retry-After"])
    assert 1 <= retry_after <= 60


def test_legacy_mount_is_rate_limited_too(limited_client: TestClient) -> None:
    for _ in range(LIMIT):
        _hit(limited_client, "/api/products")
    assert _hit(limited_client, "/api/products").status_code == 429


def test_health_and_root_are_exempt(limited_client: TestClient) -> None:
    """Probes must keep answering even for an exhausted client."""
    for _ in range(LIMIT):
        _hit(limited_client)
    assert _hit(limited_client, "/api/health").status_code == 200
    assert _hit(limited_client, "/api/v1/health").status_code == 200
    assert _hit(limited_client, "/").status_code == 200
    # ...while the API itself stays limited.
    assert _hit(limited_client).status_code == 429


def test_429_still_carries_cors_headers(limited_client: TestClient) -> None:
    """CORS must wrap the limiter so browsers can read the 429 body."""
    for _ in range(LIMIT + 1):
        _hit(limited_client)
    response = limited_client.get("/api/v1/products", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 429
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


@pytest.fixture()
def unlimited_client(engine: object, shared_artifacts: Path) -> Iterator[TestClient]:
    settings = Settings(
        rate_limit_enabled=False,
        rate_limit_per_minute=1,
        artifacts_dir=shared_artifacts,
        _env_file=None,
    )
    application = create_app(settings)
    with TestClient(application) as client:
        yield client


def test_rate_limit_can_be_disabled(unlimited_client: TestClient) -> None:
    for _ in range(10):
        assert _hit(unlimited_client).status_code == 200
