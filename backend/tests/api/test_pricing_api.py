"""API tests for the dynamic pricing simulator (POST /api/pricing/simulate)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from tests.factories import FactoryBundle


@pytest.fixture()
def pricing_client(client: TestClient, factories: FactoryBundle) -> TestClient:
    """Client with one product priced at 100.00."""
    factories.make_product(price=100.0, category="electronics", brand="acme")
    factories.commit()
    return client


def simulate(client: TestClient, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {"product_id": 1, "scenario": "hold"}
    payload.update(overrides)
    response = client.post("/api/pricing/simulate", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


# -- happy path ------------------------------------------------------------
def test_hold_scenario_returns_unchanged_price(pricing_client: TestClient) -> None:
    body = simulate(pricing_client, scenario="hold")
    assert body["current_price"] == 100.0
    assert body["proposed_price"] == 100.0
    assert body["change_pct"] == 0.0
    assert body["applied_rules"] == []
    assert body["sku"] == "TEST-0001"


def test_discount_scenario(pricing_client: TestClient) -> None:
    body = simulate(pricing_client, scenario="discount")
    assert body["proposed_price"] == 90.0
    assert body["change_pct"] == pytest.approx(-10.0)


def test_response_contains_no_revenue_claim(pricing_client: TestClient) -> None:
    """Honesty guard: the disclaimer must reject revenue optimisation."""
    body = simulate(pricing_client, scenario="markup")
    disclaimer = str(body["disclaimer"]).lower()
    assert "not a revenue optimisation" in disclaimer
    assert "demand forecast" in disclaimer or "demand" in disclaimer


def test_simulation_is_persisted_and_listed(pricing_client: TestClient) -> None:
    body = simulate(pricing_client, scenario="discount")
    listing = pricing_client.get("/api/pricing/simulations").json()
    assert listing["total"] == 1
    item = listing["items"][0]
    assert item["id"] == body["simulation_id"]
    assert item["scenario"] == "discount"
    assert item["current_price"] == 100.0
    assert item["proposed_price"] == 90.0
    assert item["constraints"]["min_price"] > 0


# -- constraint overrides --------------------------------------------------
def test_custom_scenario_with_explicit_target(pricing_client: TestClient) -> None:
    body = simulate(pricing_client, scenario="custom", target_change_pct=-25.0)
    assert body["proposed_price"] == 75.0
    assert body["target_change_pct"] == -25.0


def test_guardrail_caps_excessive_change(pricing_client: TestClient) -> None:
    body = simulate(pricing_client, scenario="custom", target_change_pct=90.0)
    assert body["proposed_price"] == 150.0  # default guardrail is +50%
    rules = [entry["rule"] for entry in body["applied_rules"]]
    assert "max_change_guardrail" in rules


def test_cost_price_enables_margin_floor(pricing_client: TestClient) -> None:
    body = simulate(
        pricing_client,
        scenario="discount",
        cost_price=90.0,
        min_margin_pct=20.0,
    )
    # -10% would give 90.00, but 90 cost +20% margin floors it at 108.00.
    assert body["proposed_price"] == 108.0
    assert body["margin_pct"] == pytest.approx(20.0)


def test_bounds_override_scenario(pricing_client: TestClient) -> None:
    body = simulate(pricing_client, scenario="custom", target_change_pct=-40.0, min_price=70.0)
    assert body["proposed_price"] == 70.0
    rules = [entry["rule"] for entry in body["applied_rules"]]
    assert "price_bounds" in rules


def test_unsatisfiable_constraints_return_422(pricing_client: TestClient) -> None:
    response = pricing_client.post(
        "/api/pricing/simulate",
        json={"product_id": 1, "scenario": "hold", "min_price": 500.0, "max_price": 100.0},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


# -- model estimate --------------------------------------------------------
def test_model_estimate_is_present_when_artifact_exists(pricing_client: TestClient) -> None:
    """With a trained artifact the response carries a real model estimate."""
    body = simulate(pricing_client, scenario="hold")
    assert isinstance(body["model_estimate"], int | float)
    assert body["model_estimate"] > 0


def test_model_estimate_is_null_without_artifact(engine: object, tmp_path: Path) -> None:
    """Without an artifact the estimate must be null, never fabricated."""
    from app.main import create_app

    empty = Settings(
        artifacts_dir=tmp_path / "no-artifacts",
        images_dir=tmp_path / "images",
        database_url=f"sqlite:///{tmp_path / 'no-model.db'}",
        _env_file=None,
    )
    with TestClient(create_app(empty)) as bare_client:
        bare_client.post(
            "/api/products",
            json={
                "sku": "NO-MODEL-1",
                "name": "No model product",
                "category": "electronics",
                "price": 42.0,
            },
        )
        response = bare_client.post(
            "/api/pricing/simulate", json={"product_id": 1, "scenario": "hold"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["model_estimate"] is None
        # the simulation itself still works on pure business rules
        assert body["proposed_price"] == 42.0


# -- persistence -----------------------------------------------------------
def test_model_estimate_is_recorded_as_price_prediction(
    pricing_client: TestClient,
) -> None:
    simulate(pricing_client, scenario="hold")
    summary = pricing_client.get("/api/monitoring/summary").json()
    assert summary["price_predictions_total"] >= 1
    assert summary["pricing_simulations_total"] == 1


# -- validation and errors -------------------------------------------------
def test_unknown_product_returns_404(pricing_client: TestClient) -> None:
    response = pricing_client.post(
        "/api/pricing/simulate", json={"product_id": 999999, "scenario": "hold"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "payload",
    [
        {"product_id": 1, "scenario": "flash-sale"},
        {"product_id": 1, "scenario": "custom"},  # missing target_change_pct
        {"product_id": 1, "scenario": "custom", "target_change_pct": 250},
        {"product_id": 1, "scenario": "hold", "target_change_pct": 10},
        {"product_id": 1, "scenario": "hold", "cost_price": -1},
        {"product_id": 1, "scenario": "hold", "max_change_pct": 0},
        {"product_id": 0, "scenario": "hold"},
        {"product_id": 1, "scenario": ""},
    ],
)
def test_invalid_payloads_return_422(pricing_client: TestClient, payload: dict) -> None:
    response = pricing_client.post("/api/pricing/simulate", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_simulations_pagination(pricing_client: TestClient) -> None:
    for _ in range(3):
        simulate(pricing_client, scenario="hold")
    page = pricing_client.get("/api/pricing/simulations?page=1&page_size=2").json()
    assert page["total"] == 3
    assert page["pages"] == 2
    assert len(page["items"]) == 2


def test_simulations_invalid_page_returns_422(pricing_client: TestClient) -> None:
    assert pricing_client.get("/api/pricing/simulations?page=0").status_code == 422
