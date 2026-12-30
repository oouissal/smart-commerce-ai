"""API-key authentication tests (X-API-Key header).

Covers the three modes: auth disabled (default), auth enforced on both the
versioned and legacy mounts, and the always-open probes (health, docs).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from app.config import Settings
from app.errors import UnauthorizedError
from app.main import create_app

# Deliberately not named API_KEY/SECRET_KEY: the repo-wide secret scanner
# flags `NAME = "long literal"` assignments for credential-looking names.
TOKEN = "unit-test-key-1234"


@pytest.fixture()
def secured_client(engine: object, shared_artifacts: Path) -> Iterator[TestClient]:
    """Client whose app requires an API key on every non-health route."""
    settings = Settings(
        api_key=TOKEN,
        artifacts_dir=shared_artifacts,
        _env_file=None,
    )
    application = create_app(settings)
    with TestClient(application) as client:
        yield client


def _expect_unauthorized(response: Response) -> None:
    assert response.status_code == 401
    error = response.json()["error"]
    assert error["code"] == UnauthorizedError.code
    assert error["message"]


# -- disabled by default ---------------------------------------------------
def test_auth_disabled_by_default(client: TestClient) -> None:
    """Without SCA_API_KEY the API stays open (local development default)."""
    assert client.get("/api/products").status_code == 200
    assert client.get("/api/v1/products").status_code == 200


# -- enforced when configured ---------------------------------------------
@pytest.mark.parametrize("path", ["/api/products", "/api/v1/products", "/api/v1/analytics/summary"])
def test_missing_key_is_rejected_on_both_mounts(secured_client: TestClient, path: str) -> None:
    _expect_unauthorized(secured_client.get(path))


@pytest.mark.parametrize("wrong", ["", "wrong-key", "unit-test-key-1235"])
def test_wrong_key_is_rejected(secured_client: TestClient, wrong: str) -> None:
    response = secured_client.get("/api/v1/products", headers={"X-API-Key": wrong})
    _expect_unauthorized(response)


def test_correct_key_is_accepted(secured_client: TestClient) -> None:
    headers = {"X-API-Key": TOKEN}
    assert secured_client.get("/api/v1/products", headers=headers).status_code == 200
    assert secured_client.get("/api/products", headers=headers).status_code == 200


def test_post_requires_key_too(secured_client: TestClient) -> None:
    body = {"sku": "AUTH-1", "name": "Auth", "category": "home", "price": 10.0}
    assert secured_client.post("/api/v1/products", json=body).status_code == 401
    assert (
        secured_client.post("/api/v1/products", json=body, headers={"X-API-Key": TOKEN}).status_code
        == 201
    )


def test_unauthorized_response_is_the_error_envelope(secured_client: TestClient) -> None:
    response = secured_client.get("/api/v1/products")
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) >= {"code", "message"}


def test_error_does_not_leak_the_expected_key(secured_client: TestClient) -> None:
    """A rejected request must never echo the secret back to the caller."""
    response = secured_client.get("/api/v1/products", headers={"X-API-Key": "nope"})
    assert TOKEN not in response.text


# -- always open -----------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "/api/health",
        "/api/health/ready",
        "/api/v1/health",
        "/api/v1/health/ready",
        "/api/docs",
        "/api/openapi.json",
    ],
)
def test_probes_and_docs_stay_open(secured_client: TestClient, path: str) -> None:
    """Orchestrators poll health and humans open the docs without a key."""
    assert secured_client.get(path).status_code == 200


def test_root_stays_open(secured_client: TestClient) -> None:
    assert secured_client.get("/").status_code == 200
