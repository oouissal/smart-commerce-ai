"""API versioning tests: documented /api/v1 plus the legacy /api alias.

Both mounts must serve identical behaviour and error envelopes; only the
versioned paths appear in the OpenAPI document.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

LEGACY_ONLY = ["/api/products", "/api/search/semantic", "/api/price/predict"]


def test_v1_serves_products(client: TestClient) -> None:
    response = client.get("/api/v1/products")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"items", "total", "page", "page_size", "pages"}


def test_both_mounts_return_identical_payloads(seeded_client: TestClient) -> None:
    v1 = seeded_client.get("/api/v1/products")
    legacy = seeded_client.get("/api/products")
    assert v1.status_code == legacy.status_code == 200
    assert v1.json() == legacy.json()


def test_v1_health_probes(client: TestClient) -> None:
    assert client.get("/api/v1/health").json()["status"] == "ok"
    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    assert ready.json()["database"] == "ok"


@pytest.mark.parametrize(
    ("path", "code"),
    [
        ("/api/v1/products/999999", "not_found"),
        ("/api/products/999999", "not_found"),
        ("/api/v1/nope", "not_found"),
        ("/api/nope", "not_found"),
    ],
)
def test_error_envelope_is_identical_on_both_mounts(
    client: TestClient, path: str, code: str
) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == code


def test_validation_errors_match_across_mounts(client: TestClient) -> None:
    v1 = client.get("/api/v1/products", params={"page_size": 10_000})
    legacy = client.get("/api/products", params={"page_size": 10_000})
    assert v1.status_code == legacy.status_code == 422
    assert v1.json()["error"]["code"] == legacy.json()["error"]["code"]


def test_openapi_documents_only_versioned_paths(client: TestClient) -> None:
    paths = client.get("/api/openapi.json").json()["paths"]
    for legacy in LEGACY_ONLY:
        assert legacy not in paths, f"legacy alias must stay undocumented: {legacy}"
        assert f"/api/v1{legacy[4:]}" in paths, f"missing documented path for {legacy}"


def test_mutating_endpoints_work_on_v1(seeded_client: TestClient) -> None:
    created = seeded_client.post(
        "/api/v1/products",
        json={"sku": "V1-1", "name": "V1", "category": "home", "price": 9.99},
    )
    assert created.status_code == 201
    product_id = created.json()["id"]
    assert seeded_client.get(f"/api/v1/products/{product_id}").status_code == 200
    assert seeded_client.delete(f"/api/v1/products/{product_id}").status_code == 204
