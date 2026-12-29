"""API tests: product management, validation, pagination and error handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.factories import FactoryBundle


def make_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "sku": "API-001",
        "name": "API Product",
        "description": "created by tests",
        "category": "electronics",
        "brand": "acme",
        "price": 99.5,
        "rating": 4.2,
        "num_reviews": 11,
        "weight_kg": 2.0,
        "warranty_months": 12,
    }
    payload.update(overrides)
    return payload


# -- health ---------------------------------------------------------------
def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]


def test_readiness_endpoint(client: TestClient) -> None:
    response = client.get("/api/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["database"] == "ok"
    assert body["price_model"] in {"ok", "missing"}


def test_root_documents_endpoints(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/api/docs"


# -- create ----------------------------------------------------------------
def test_create_product_returns_201(client: TestClient) -> None:
    response = client.post("/api/products", json=make_payload())
    assert response.status_code == 201
    body = response.json()
    assert body["sku"] == "API-001"
    assert body["id"] > 0
    assert "created_at" in body


def test_create_product_persists_for_subsequent_get(client: TestClient) -> None:
    created = client.post("/api/products", json=make_payload()).json()
    fetched = client.get(f"/api/products/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["name"] == "API Product"


def test_create_duplicate_sku_returns_409(client: TestClient) -> None:
    client.post("/api/products", json=make_payload())
    response = client.post("/api/products", json=make_payload(name="Other"))
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "duplicate_sku"


def test_create_duplicate_sku_is_case_insensitive(client: TestClient) -> None:
    client.post("/api/products", json=make_payload(sku="Case-1"))
    response = client.post("/api/products", json=make_payload(sku="case-1"))
    assert response.status_code == 409


@pytest.mark.parametrize(
    "override",
    [
        {"price": 0},
        {"price": -5},
        {"name": ""},
        {"sku": ""},
        {"rating": 9},
        {"num_reviews": -1},
        {"weight_kg": -1},
        {"warranty_months": -1},
        {"category": ""},
    ],
)
def test_create_product_validation_errors(client: TestClient, override: dict[str, object]) -> None:
    response = client.post("/api/products", json=make_payload(**override))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_create_product_missing_body(client: TestClient) -> None:
    response = client.post("/api/products", json={})
    assert response.status_code == 422


def test_create_product_wrong_type(client: TestClient) -> None:
    response = client.post("/api/products", json=make_payload(price="cheap"))
    assert response.status_code == 422


def test_create_product_injection_attempt_in_sku_rejected(client: TestClient) -> None:
    response = client.post("/api/products", json=make_payload(sku="'; DROP TABLE products; --"))
    assert response.status_code == 422


# -- read ------------------------------------------------------------------
def test_get_product_not_found(client: TestClient) -> None:
    response = client.get("/api/products/999999")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_get_product_invalid_id(client: TestClient) -> None:
    response = client.get("/api/products/not-a-number")
    assert response.status_code == 422


def test_get_product_negative_id(client: TestClient) -> None:
    response = client.get("/api/products/-1")
    assert response.status_code == 404


def test_list_products_empty(client: TestClient) -> None:
    response = client.get("/api/products")
    assert response.status_code == 200
    body = response.json()
    assert body["items"] == []
    assert body["total"] == 0
    assert body["pages"] == 0


def test_list_products_pagination(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(25)
    factories.commit()

    page1 = client.get("/api/products?page=1&page_size=10").json()
    page3 = client.get("/api/products?page=3&page_size=10").json()

    assert page1["total"] == 25
    assert page1["pages"] == 3
    assert len(page1["items"]) == 10
    assert len(page3["items"]) == 5
    ids1 = {item["id"] for item in page1["items"]}
    ids3 = {item["id"] for item in page3["items"]}
    assert ids1.isdisjoint(ids3)


def test_list_products_page_beyond_end(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(3)
    factories.commit()
    body = client.get("/api/products?page=50&page_size=10").json()
    assert body["items"] == []
    assert body["total"] == 3


def test_list_products_invalid_page(client: TestClient) -> None:
    assert client.get("/api/products?page=0").status_code == 422
    assert client.get("/api/products?page_size=0").status_code == 422
    assert client.get("/api/products?page_size=1000").status_code == 422


def test_list_products_invalid_sort(client: TestClient) -> None:
    response = client.get("/api/products?sort=__import__")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_list_products_min_greater_than_max_price(client: TestClient) -> None:
    response = client.get("/api/products?min_price=100&max_price=10")
    assert response.status_code == 422


def test_list_products_filter_by_category(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(3, category="books")
    factories.make_products(2, category="toys")
    factories.commit()
    body = client.get("/api/products?category=toys").json()
    assert body["total"] == 2
    assert all(item["category"] == "toys" for item in body["items"])


def test_list_products_filter_by_price(client: TestClient, factories: FactoryBundle) -> None:
    for price in (10.0, 50.0, 900.0):
        factories.make_product(price=price)
    factories.commit()
    body = client.get("/api/products?min_price=20&max_price=100").json()
    assert body["total"] == 1
    assert body["items"][0]["price"] == 50.0


def test_list_products_search(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_product(name="Quantum Blender")
    factories.make_product(name="Plain Kettle")
    factories.commit()
    body = client.get("/api/products?search=quantum").json()
    assert body["total"] == 1


def test_list_products_sort_price_desc(client: TestClient, factories: FactoryBundle) -> None:
    for price in (5.0, 500.0, 50.0):
        factories.make_product(price=price)
    factories.commit()
    items = client.get("/api/products?sort=-price").json()["items"]
    assert [item["price"] for item in items] == [500.0, 50.0, 5.0]


def test_categories_endpoint(client: TestClient, factories: FactoryBundle) -> None:
    factories.make_products(2, category="books")
    factories.make_products(1, category="toys")
    factories.commit()
    response = client.get("/api/products/categories")
    assert response.status_code == 200
    assert response.json() == ["books", "toys"]


# -- update ----------------------------------------------------------------
def test_update_product(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product()
    factories.commit()

    response = client.put(f"/api/products/{product.id}", json={"price": 42.0})
    assert response.status_code == 200
    assert response.json()["price"] == 42.0
    assert response.json()["name"] == product.name


def test_update_product_not_found(client: TestClient) -> None:
    response = client.put("/api/products/123456", json={"price": 1.0})
    assert response.status_code == 404


def test_update_product_empty_body(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product()
    factories.commit()
    response = client.put(f"/api/products/{product.id}", json={})
    assert response.status_code == 422


def test_update_product_invalid_value(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product()
    factories.commit()
    response = client.put(f"/api/products/{product.id}", json={"price": -3})
    assert response.status_code == 422


def test_update_product_duplicate_sku(client: TestClient, factories: FactoryBundle) -> None:
    first = factories.make_product(sku="DUP-A")
    factories.make_product(sku="DUP-B")
    factories.commit()
    response = client.put(f"/api/products/{first.id}", json={"sku": "dup-b"})
    assert response.status_code == 409


def test_update_product_keeps_own_sku(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product(sku="KEEP-1")
    factories.commit()
    response = client.put(f"/api/products/{product.id}", json={"sku": "keep-1"})
    assert response.status_code == 200


def test_update_product_null_price_does_not_wipe_value(
    client: TestClient, factories: FactoryBundle
) -> None:
    product = factories.make_product(price=77.0)
    factories.commit()
    response = client.put(f"/api/products/{product.id}", json={"price": None})
    assert response.status_code == 200
    assert response.json()["price"] == 77.0


# -- delete ----------------------------------------------------------------
def test_delete_product(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product()
    factories.commit()

    response = client.delete(f"/api/products/{product.id}")
    assert response.status_code == 204
    assert client.get(f"/api/products/{product.id}").status_code == 404


def test_delete_product_not_found(client: TestClient) -> None:
    assert client.delete("/api/products/999999").status_code == 404


def test_delete_then_recreate_same_sku(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product(sku="RECYCLE-1")
    factories.commit()
    client.delete(f"/api/products/{product.id}")
    response = client.post("/api/products", json=make_payload(sku="RECYCLE-1"))
    assert response.status_code == 201


# -- mutation invalidates the ML cache ------------------------------------
def test_creating_product_makes_it_searchable(client: TestClient, factories: FactoryBundle) -> None:
    response = client.post("/api/search/semantic", json={"query": "zeppelin", "limit": 5})
    assert response.status_code == 200
    assert response.json()["count"] == 0

    client.post("/api/products", json=make_payload(name="Zeppelin Loudspeaker"))
    after = client.post("/api/search/semantic", json={"query": "zeppelin", "limit": 5})
    assert after.json()["count"] == 1
