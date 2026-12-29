"""Integration tests: full-stack workflows across API, DB and ML."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.factories import FactoryBundle


def test_health_reports_ready(client: TestClient) -> None:
    body = client.get("/api/health/ready").json()
    assert body["status"] in ("ready", "degraded")
    assert body["database"] in ("ok", "error")
    assert body["price_model"] in ("ok", "missing")
    assert body["version"]


def test_create_then_read_then_update_then_delete(client: TestClient) -> None:
    created = client.post(
        "/api/products",
        json={
            "sku": "FLOW-1",
            "name": "Flow Product",
            "category": "home",
            "brand": "acme",
            "price": 42.0,
        },
    )
    assert created.status_code == 201
    product_id = created.json()["id"]

    read = client.get(f"/api/products/{product_id}")
    assert read.status_code == 200
    assert read.json()["sku"] == "FLOW-1"

    updated = client.put(f"/api/products/{product_id}", json={"price": 55.0, "rating": 4.5})
    assert updated.status_code == 200
    assert updated.json()["price"] == 55.0
    assert updated.json()["rating"] == 4.5

    deleted = client.delete(f"/api/products/{product_id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/products/{product_id}").status_code == 404


def test_new_product_is_immediately_searchable(
    client: TestClient, seeded_client: TestClient
) -> None:
    """Search must see writes without any manual cache refresh."""
    client.post(
        "/api/products",
        json={
            "sku": "SEARCH-NEW",
            "name": "Quantum Flux Capacitor",
            "category": "electronics",
            "brand": "voltix",
            "price": 199.0,
            "description": "flux capacitor device",
        },
    )
    response = client.post("/api/search/semantic", json={"query": "quantum flux"})
    assert response.status_code == 200
    assert response.json()["count"] >= 1
    assert any(item["product"]["sku"] == "SEARCH-NEW" for item in response.json()["results"])


def test_deleting_product_removes_it_from_search(
    client: TestClient, factories: FactoryBundle
) -> None:
    product = factories.make_product(name="Disposable Widget", sku="GONE-1")
    factories.commit()
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]

    before = client.post("/api/search/semantic", json={"query": "disposable"})
    assert before.json()["count"] == 1

    client.delete(f"/api/products/{product.id}")
    after = client.post("/api/search/semantic", json={"query": "disposable"})
    assert after.json()["count"] == 0


def test_create_product_updates_analytics(client: TestClient, seeded_client: TestClient) -> None:
    before = client.get("/api/analytics/summary").json()["total_products"]
    client.post(
        "/api/products",
        json={"sku": "ANA-1", "name": "A", "category": "home", "price": 10.0},
    )
    after = client.get("/api/analytics/summary").json()["total_products"]
    assert after == before + 1


def test_full_lifecycle_scenario(client: TestClient) -> None:
    """The complete buyer journey in one session."""
    # 1. Seed catalogue
    for i in range(5):
        response = client.post(
            "/api/products",
            json={
                "sku": f"JOURNEY-{i}",
                "name": f"Journey Product {i}",
                "category": "electronics" if i % 2 else "home",
                "brand": "acme",
                "price": 20.0 + i * 10,
                "rating": 3.0 + i * 0.4,
                "num_reviews": i * 5,
            },
        )
        assert response.status_code == 201

    # 2. Browse
    listing = client.get("/api/products?page_size=10").json()
    assert listing["total"] == 5

    # 3. Filter
    filtered = client.get("/api/products", params={"category": "electronics"}).json()
    assert filtered["total"] == 2

    # 4. Search
    search = client.post("/api/search/semantic", json={"query": "journey product"})
    assert search.json()["count"] == 5

    # 5. Recommend (cold start: no users yet)
    recs = client.get("/api/recommendations?limit=3").json()
    assert recs["count"] == 3
    assert recs["strategy"] == "cold_start"
    assert len(recs["results"]) == 3

    # 6. Price estimate
    price = client.post(
        "/api/price/predict",
        json={
            "category": "electronics",
            "brand": "acme",
            "rating": 4.0,
            "num_reviews": 10,
            "weight_kg": 1.5,
            "warranty_months": 12,
        },
    )
    assert price.status_code == 200
    assert price.json()["predicted_price"] > 0

    # 7. Analytics reflect everything
    summary = client.get("/api/analytics/summary").json()
    assert summary["total_products"] == 5
    assert len(summary["category_breakdown"]) == 2


def test_seeded_recommendations_are_personalised(
    seeded_client: TestClient,
) -> None:
    """With interaction data present, a known user gets collaborative recs."""
    body = seeded_client.get("/api/recommendations/1?limit=5").json()
    assert body["count"] > 0
    assert body["strategy"] == "collaborative"
    # The visitor endpoint is cold start by definition.
    visitor = seeded_client.get("/api/recommendations?limit=5").json()
    assert visitor["strategy"] == "cold_start"
    assert visitor["count"] > 0


def test_unknown_user_recommendations_still_work(seeded_client: TestClient) -> None:
    body = seeded_client.get("/api/recommendations/999999?limit=5").json()
    assert body["count"] == 5
    assert body["strategy"] == "cold_start"


def test_visual_search_roundtrip(client: TestClient, factories: FactoryBundle, settings) -> None:
    """Store a product image, then find that same product by uploading it."""
    from app.ml.synthetic import make_image_bytes

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    payload = make_image_bytes("electronics", "acme", variant=0)
    (settings.images_dir / "ROUNDTRIP-1.png").write_bytes(payload)

    product = factories.make_product(
        sku="ROUNDTRIP-1",
        category="electronics",
        brand="acme",
        image_path="ROUNDTRIP-1.png",
    )
    factories.commit()
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]

    response = client.post(
        "/api/search/visual",
        files={"file": ("query.png", payload, "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert results, "the indexed product must be found"
    assert results[0]["product"]["id"] == product.id
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-9)
    scores = [item["score"] for item in results]
    assert scores == sorted(scores, reverse=True)


def test_pagination_is_stable_across_requests(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(25)
    factories.commit()

    page1 = client.get("/api/products?page=1&page_size=10").json()
    page2 = client.get("/api/products?page=2&page_size=10").json()
    page3 = client.get("/api/products?page=3&page_size=10").json()

    ids = [item["id"] for item in page1["items"] + page2["items"] + page3["items"]]
    assert len(ids) == 25
    assert len(set(ids)) == 25, "pages must not overlap"
    assert page1["total"] == 25


def test_duplicate_sku_across_requests_is_rejected(client: TestClient) -> None:
    payload = {
        "sku": "DUP-1",
        "name": "First",
        "category": "home",
        "price": 10.0,
    }
    assert client.post("/api/products", json=payload).status_code == 201
    second = client.post("/api/products", json={**payload, "name": "Second"})
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "duplicate_sku"


def test_case_insensitive_duplicate_sku(client: TestClient) -> None:
    payload = {"sku": "CASE-1", "name": "A", "category": "home", "price": 1.0}
    assert client.post("/api/products", json=payload).status_code == 201
    second = client.post("/api/products", json={**payload, "sku": "case-1"})
    assert second.status_code == 409


def test_search_returns_identical_results_for_repeat_queries(
    seeded_client: TestClient,
) -> None:
    first = seeded_client.post("/api/search/semantic", json={"query": "wireless"})
    second = seeded_client.post("/api/search/semantic", json={"query": "wireless"})
    assert first.json() == second.json()


def test_api_is_stateless_across_clients(tmp_path) -> None:
    """Two app instances over the same database see the same data."""
    from fastapi.testclient import TestClient as TC

    from app.config import Settings
    from app.main import create_app

    db = tmp_path / "shared.db"
    settings = Settings(
        database_url=f"sqlite:///{db}",
        artifacts_dir=tmp_path / "artifacts",
        images_dir=tmp_path / "images",
        _env_file=None,
    )
    with TC(create_app(settings)) as first, TC(create_app(settings)) as second:
        created = first.post(
            "/api/products",
            json={"sku": "SHARED-1", "name": "Shared", "category": "home", "price": 5.0},
        )
        assert created.status_code == 201
        assert second.get("/api/products/1").json()["sku"] == "SHARED-1"


def test_concurrent_sequential_requests_do_not_corrupt_state(
    client: TestClient, seeded_client: TestClient
) -> None:
    """Rapid sequential mutations keep totals consistent."""
    initial = client.get("/api/analytics/summary").json()["total_products"]
    for i in range(10):
        assert (
            client.post(
                "/api/products",
                json={"sku": f"BURST-{i}", "name": f"B {i}", "category": "home", "price": 1.0},
            ).status_code
            == 201
        )
    final = client.get("/api/analytics/summary").json()["total_products"]
    assert final == initial + 10


@pytest.mark.parametrize(
    ("query", "limit"),
    [("", 5), ("a", 1), ("   ", 3), ("!!", 2), ("valid query", 4)],
)
def test_search_edge_inputs_return_cleanly(
    seeded_client: TestClient, query: str, limit: int
) -> None:
    """Blank queries are rejected by schema validation, never crash."""
    response = seeded_client.post("/api/search/semantic", json={"query": query, "limit": limit})
    if query.strip():
        assert response.status_code == 200
        assert response.json()["count"] <= limit
    else:
        assert response.status_code == 422
    assert response.status_code < 500
