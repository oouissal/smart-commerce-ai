"""API tests for analytics and cross-cutting error handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.factories import FactoryBundle


# -- analytics -------------------------------------------------------------
def test_analytics_empty_database(client: TestClient) -> None:
    body = client.get("/api/analytics/summary").json()
    assert body["total_products"] == 0
    assert body["total_users"] == 0
    assert body["total_interactions"] == 0
    assert body["category_breakdown"] == []
    assert body["top_products"] == []


def test_analytics_matches_seeded_data(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(4, price=100.0, rating=4.0, num_reviews=10)
    factories.make_users(2)
    factories.commit()

    body = client.get("/api/analytics/summary").json()
    assert body["total_products"] == 4
    assert body["total_users"] == 2
    assert body["total_interactions"] == 0
    assert body["average_price"] == 100.0
    assert body["min_price"] == 100.0
    assert body["max_price"] == 100.0


def test_analytics_counts_interactions(client: TestClient, factories: FactoryBundle) -> None:
    products = factories.make_products(3)
    users = factories.make_users(2)
    factories.make_interaction(users[0], products[0])
    factories.make_interaction(users[0], products[1], kind="purchase")
    factories.commit()

    body = client.get("/api/analytics/summary").json()
    assert body["total_interactions"] == 2


def test_analytics_category_breakdown(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(3, category="books", price=10.0)
    factories.make_products(1, category="toys", price=50.0)
    factories.commit()

    body = client.get("/api/analytics/summary").json()
    breakdown = {row["category"]: row for row in body["category_breakdown"]}
    assert breakdown["books"]["count"] == 3
    assert breakdown["books"]["average_price"] == 10.0
    assert breakdown["toys"]["count"] == 1
    assert breakdown["toys"]["average_price"] == 50.0


def test_analytics_breakdown_is_sorted_by_count(
    client: TestClient, factories: FactoryBundle
) -> None:
    factories.make_products(5, category="books")
    factories.make_products(2, category="toys")
    factories.make_products(1, category="home")
    factories.commit()

    counts = [
        row["count"] for row in client.get("/api/analytics/summary").json()["category_breakdown"]
    ]
    assert counts == sorted(counts, reverse=True)


def test_analytics_top_products_ordered_by_rating(
    client: TestClient, factories: FactoryBundle
) -> None:
    factories.make_product(name="Low", rating=2.0, num_reviews=100)
    factories.make_product(name="High", rating=5.0, num_reviews=1)
    factories.make_product(name="Mid", rating=3.5, num_reviews=50)
    factories.commit()

    top = client.get("/api/analytics/summary?top_limit=2").json()["top_products"]
    assert [item["name"] for item in top] == ["High", "Mid"]


def test_analytics_top_limit_validation(client: TestClient) -> None:
    assert client.get("/api/analytics/summary?top_limit=0").status_code == 422
    assert client.get("/api/analytics/summary?top_limit=500").status_code == 422


# -- error handling --------------------------------------------------------
def test_unknown_route_returns_404_envelope(client: TestClient) -> None:
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"


def test_unknown_route_outside_api(client: TestClient) -> None:
    assert client.get("/nope").status_code == 404


def test_method_not_allowed(client: TestClient) -> None:
    response = client.delete("/api/health")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


def test_validation_error_envelope_shape(client: TestClient) -> None:
    response = client.get("/api/products?page=0")
    body = response.json()
    assert set(body.keys()) == {"error"}
    assert set(body["error"].keys()) >= {"code", "message"}
    assert body["error"]["code"] == "validation_error"
    assert isinstance(body["error"]["details"], dict)


def test_validation_error_details_include_field_location(client: TestClient) -> None:
    response = client.get("/api/products?page=0")
    errors = response.json()["error"]["details"]["errors"]
    assert errors
    assert any("page" in error["loc"] for error in errors)


def test_malformed_json_body(client: TestClient) -> None:
    response = client.post(
        "/api/products",
        content=b"{not json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422


def test_unsupported_media_type_for_json_endpoint(client: TestClient) -> None:
    response = client.post(
        "/api/products",
        content=b"sku=1",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 422


def test_error_responses_do_not_leak_stack_traces(client: TestClient) -> None:
    for url in ("/api/products/999999", "/api/products?page=0", "/api/nope"):
        text = client.get(url).text
        assert "Traceback" not in text
        assert 'File "' not in text
        assert "sqlalchemy" not in text.lower()


def test_head_request_on_health(client: TestClient) -> None:
    response = client.head("/api/health")
    assert response.status_code in (200, 405)


def test_openapi_document_is_available(client: TestClient) -> None:
    response = client.get("/api/openapi.json")
    assert response.status_code == 200
    document = response.json()
    paths = document["paths"]
    # The canonical, documented API is versioned under /api/v1...
    assert "/api/v1/products" in paths
    assert "/api/v1/search/visual" in paths
    assert "/api/v1/price/predict" in paths
    # ...the legacy /api alias still serves traffic but stays undocumented.
    assert "/api/products" not in paths
    # Every router's error responses $ref this shared component.
    assert "ErrorEnvelope" in document["components"]["schemas"]


@pytest.mark.parametrize(
    "url",
    [
        "/api/products/0",
        "/api/products/-99",
        "/api/products/99999999999999999999",
        "/api/products/1e9",
    ],
)
def test_invalid_product_ids(client: TestClient, url: str) -> None:
    response = client.get(url)
    assert response.status_code in (404, 422)
