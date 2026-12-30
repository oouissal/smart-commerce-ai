"""Idempotency-Key tests for the persisting POST endpoints.

Guarantees under test: a repeat with the same key replays the stored
response without writing a second audit row; the same key with a different
payload is a 409; without a key every request is independent.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.errors import ValidationError
from app.idempotency import MAX_KEY_LENGTH
from app.idempotency import IdempotencyConflictError as Conflict

PREDICT_BODY = {
    "category": "home",
    "brand": "acme",
    "rating": 4.5,
    "num_reviews": 10,
    "weight_kg": 2.0,
    "warranty_months": 24,
}


def _predictions_total(client: TestClient) -> int:
    return int(client.get("/api/monitoring/summary").json()["price_predictions_total"])


def _simulations_total(client: TestClient) -> int:
    return int(client.get("/api/monitoring/summary").json()["pricing_simulations_total"])


# -- price.predict ---------------------------------------------------------
def test_same_key_replays_response_without_new_row(client: TestClient) -> None:
    headers = {"Idempotency-Key": "predict-key-1"}
    first = client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers)
    assert first.status_code == 200
    total_after_first = _predictions_total(client)
    assert total_after_first == 1

    second = client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers)
    assert second.status_code == 200
    assert second.json() == first.json()
    assert _predictions_total(client) == total_after_first  # no duplicate write


def test_same_key_different_payload_is_409(client: TestClient) -> None:
    headers = {"Idempotency-Key": "predict-key-2"}
    assert (
        client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers).status_code == 200
    )
    changed = {**PREDICT_BODY, "rating": 1.0}
    response = client.post("/api/v1/price/predict", json=changed, headers=headers)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == Conflict.code
    # The conflicting attempt must not have written anything.
    assert _predictions_total(client) == 1


def test_without_key_every_request_is_independent(client: TestClient) -> None:
    client.post("/api/v1/price/predict", json=PREDICT_BODY)
    client.post("/api/v1/price/predict", json=PREDICT_BODY)
    assert _predictions_total(client) == 2


def test_different_keys_do_not_replay(client: TestClient) -> None:
    client.post("/api/v1/price/predict", json=PREDICT_BODY, headers={"Idempotency-Key": "k-a"})
    client.post("/api/v1/price/predict", json=PREDICT_BODY, headers={"Idempotency-Key": "k-b"})
    assert _predictions_total(client) == 2


def test_blank_key_header_is_treated_as_absent(client: TestClient) -> None:
    headers = {"Idempotency-Key": "   "}
    client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers)
    client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers)
    assert _predictions_total(client) == 2


def test_oversized_key_is_422(client: TestClient) -> None:
    headers = {"Idempotency-Key": "x" * (MAX_KEY_LENGTH + 1)}
    response = client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == ValidationError.code
    assert _predictions_total(client) == 0


def test_key_is_scoped_per_endpoint(client: TestClient) -> None:
    """One key may be used independently against different routes."""
    headers = {"Idempotency-Key": "shared-key"}
    assert (
        client.post("/api/v1/price/predict", json=PREDICT_BODY, headers=headers).status_code == 200
    )
    body = {"product_id": 1, "scenario": "hold"}
    response = client.post("/api/v1/pricing/simulate", json=body, headers=headers)
    # Either the product exists (200) or the endpoint 404s — never a 409,
    # because the key was not consumed by price.predict for this endpoint.
    assert response.status_code in (200, 404)


# -- pricing.simulate ------------------------------------------------------
def test_simulate_replay_keeps_single_simulation(seeded_client: TestClient) -> None:
    product_id = seeded_client.get("/api/v1/products").json()["items"][0]["id"]
    # 'custom' requires target_change_pct; discount/markup forbid it.
    body = {"product_id": product_id, "scenario": "custom", "target_change_pct": -5.0}
    headers = {"Idempotency-Key": "sim-key-1"}

    first = seeded_client.post("/api/v1/pricing/simulate", json=body, headers=headers)
    assert first.status_code == 200
    assert _simulations_total(seeded_client) == 1

    second = seeded_client.post("/api/v1/pricing/simulate", json=body, headers=headers)
    assert second.status_code == 200
    assert second.json() == first.json()
    assert second.json()["simulation_id"] == first.json()["simulation_id"]
    assert _simulations_total(seeded_client) == 1


def test_simulate_conflicting_payload_is_409(seeded_client: TestClient) -> None:
    product_id = seeded_client.get("/api/v1/products").json()["items"][0]["id"]
    body = {"product_id": product_id, "scenario": "custom", "target_change_pct": -5.0}
    headers = {"Idempotency-Key": "sim-key-2"}
    assert (
        seeded_client.post("/api/v1/pricing/simulate", json=body, headers=headers).status_code
        == 200
    )
    changed = {**body, "target_change_pct": -10.0}
    response = seeded_client.post("/api/v1/pricing/simulate", json=changed, headers=headers)
    assert response.status_code == 409
    assert _simulations_total(seeded_client) == 1


def test_simulate_without_key_writes_each_time(seeded_client: TestClient) -> None:
    product_id = seeded_client.get("/api/v1/products").json()["items"][0]["id"]
    body = {"product_id": product_id, "scenario": "hold"}
    seeded_client.post("/api/v1/pricing/simulate", json=body)
    seeded_client.post("/api/v1/pricing/simulate", json=body)
    assert _simulations_total(seeded_client) == 2
