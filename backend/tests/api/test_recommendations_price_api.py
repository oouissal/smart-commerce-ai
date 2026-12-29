"""API tests for recommendations and price prediction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ml.price_model import generate_training_frame, save_model, train_model
from tests.factories import FactoryBundle


# -- recommendations -------------------------------------------------------
@pytest.fixture()
def recommender_client(client: TestClient, factories: FactoryBundle) -> TestClient:
    """Six products, three users, deterministic interaction graph."""
    factories.make_products(6)
    factories.make_users(3)
    factories.make_interactions()
    factories.commit()
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]
    return client


def test_recommendations_for_visitor(recommender_client: TestClient) -> None:
    response = recommender_client.get("/api/recommendations?limit=3")
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] is None
    assert body["strategy"] == "cold_start"
    assert len(body["results"]) == 3
    assert body["count"] == 3


def test_recommendations_for_known_user(recommender_client: TestClient) -> None:
    response = recommender_client.get("/api/recommendations/1?limit=4")
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == 1
    assert body["strategy"] == "collaborative"
    assert len(body["results"]) == 4


def test_recommendations_exclude_seen_products(recommender_client: TestClient) -> None:
    """user-1 purchased products 1 and 2: they must never come back."""
    body = recommender_client.get("/api/recommendations/1?limit=10").json()
    seen = {item["product"]["id"] for item in body["results"]}
    catalogue_ids = {
        item["id"] for item in recommender_client.get("/api/products?page_size=100").json()["items"]
    }
    assert seen <= catalogue_ids
    # The two interacted products are ids 1 and 2 in this fixture.
    assert 1 not in seen and 2 not in seen


def test_recommendations_have_no_duplicates(recommender_client: TestClient) -> None:
    for url in ("/api/recommendations?limit=10", "/api/recommendations/2?limit=10"):
        body = recommender_client.get(url).json()
        ids = [item["product"]["id"] for item in body["results"]]
        assert len(ids) == len(set(ids)), f"duplicates in {url}"


def test_recommendations_for_unknown_user_falls_back_to_cold_start(
    recommender_client: TestClient,
) -> None:
    body = recommender_client.get("/api/recommendations/999999?limit=3").json()
    assert body["strategy"] == "cold_start"
    assert body["count"] == 3


def test_recommendations_for_user_without_history(recommender_client: TestClient) -> None:
    """user-3 has no interactions -> cold start despite existing."""
    body = recommender_client.get("/api/recommendations/3?limit=3").json()
    assert body["strategy"] == "cold_start"
    assert body["user_id"] == 3


def test_recommendations_respect_limit(recommender_client: TestClient) -> None:
    body = recommender_client.get("/api/recommendations/1?limit=2").json()
    assert len(body["results"]) == 2


@pytest.mark.parametrize("limit", [0, -5, 101])
def test_recommendations_invalid_limit(recommender_client: TestClient, limit: int) -> None:
    assert recommender_client.get(f"/api/recommendations?limit={limit}").status_code == 422


@pytest.mark.parametrize("user_id", [0, -1])
def test_recommendations_invalid_user_id(recommender_client: TestClient, user_id: int) -> None:
    assert recommender_client.get(f"/api/recommendations/{user_id}").status_code == 422


def test_recommendations_scores_are_bounded(recommender_client: TestClient) -> None:
    for url in ("/api/recommendations?limit=5", "/api/recommendations/1?limit=5"):
        body = recommender_client.get(url).json()
        for item in body["results"]:
            assert -1.0 <= item["score"] <= 1.0


def test_recommendations_empty_catalogue(client: TestClient) -> None:
    body = client.get("/api/recommendations?limit=5").json()
    assert body["count"] == 0
    assert body["results"] == []


def test_recommendations_is_deterministic(recommender_client: TestClient) -> None:
    first = recommender_client.get("/api/recommendations/1?limit=5").json()
    second = recommender_client.get("/api/recommendations/1?limit=5").json()
    assert first == second


def test_recommendations_include_full_product_payload(recommender_client: TestClient) -> None:
    body = recommender_client.get("/api/recommendations?limit=1").json()
    product = body["results"][0]["product"]
    for field in ("id", "sku", "name", "category", "price", "rating"):
        assert field in product


# -- price prediction ------------------------------------------------------
@pytest.fixture()
def price_client(client: TestClient, settings: Settings, shared_artifacts: Path) -> TestClient:
    """Client whose registry can load a real trained model."""
    assert (shared_artifacts / "price_model.joblib").is_file()
    return client


def valid_price_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "category": "electronics",
        "brand": "voltix",
        "rating": 4.5,
        "num_reviews": 30,
        "weight_kg": 1.2,
        "warranty_months": 24,
    }
    payload.update(overrides)
    return payload


def test_price_predict_valid_input(price_client: TestClient) -> None:
    response = price_client.post("/api/price/predict", json=valid_price_payload())
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_price"], int | float)
    assert body["currency"] == "USD"
    assert body["model_version"]


def test_price_prediction_is_finite_and_within_constraints(price_client: TestClient) -> None:
    body = price_client.post("/api/price/predict", json=valid_price_payload()).json()
    price = body["predicted_price"]
    assert price == price and price not in (float("inf"), float("-inf"))
    assert body["constraints"]["min_predicted_price"] <= price
    assert price <= body["constraints"]["max_predicted_price"]


def test_price_prediction_is_deterministic(price_client: TestClient) -> None:
    payload = valid_price_payload()
    first = price_client.post("/api/price/predict", json=payload).json()
    second = price_client.post("/api/price/predict", json=payload).json()
    assert first["predicted_price"] == second["predicted_price"]


def test_price_predict_minimal_payload(price_client: TestClient) -> None:
    response = price_client.post("/api/price/predict", json={"category": "books"})
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


def test_price_predict_unseen_category(price_client: TestClient) -> None:
    response = price_client.post(
        "/api/price/predict", json=valid_price_payload(category="underwater-basket-weaving")
    )
    assert response.status_code == 200
    price = response.json()["predicted_price"]
    assert price > 0
    assert price < float("inf")


def test_price_predict_unseen_brand(price_client: TestClient) -> None:
    response = price_client.post(
        "/api/price/predict", json=valid_price_payload(brand="brand-that-never-existed")
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "override",
    [
        {"category": ""},
        {"category": "   "},
        {"rating": -1},
        {"rating": 5.5},
        {"num_reviews": -3},
        {"weight_kg": 0},
        {"weight_kg": -2},
        {"warranty_months": -1},
        {"warranty_months": 500},
    ],
)
def test_price_predict_invalid_input(price_client: TestClient, override: dict[str, object]) -> None:
    response = price_client.post("/api/price/predict", json=valid_price_payload(**override))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_price_predict_missing_category(price_client: TestClient) -> None:
    assert price_client.post("/api/price/predict", json={}).status_code == 422


def test_price_predict_wrong_types(price_client: TestClient) -> None:
    response = price_client.post("/api/price/predict", json=valid_price_payload(rating="high"))
    assert response.status_code == 422


def test_price_model_missing_returns_503(engine: object, tmp_path: Path) -> None:
    """A missing artifact must surface as 503, not a stack trace."""
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    empty = Settings(
        artifacts_dir=tmp_path / "empty-artifacts",
        images_dir=tmp_path / "images",
        database_url=f"sqlite:///{tmp_path / 'model-missing.db'}",
        _env_file=None,
    )
    assert not empty.price_model_path.exists()

    with TestClient(create_app(empty)) as client:
        response = client.post("/api/price/predict", json={"category": "books"})
        assert response.status_code == 503
        body = response.json()
        assert body["error"]["code"] == "service_unavailable"
        assert "train" in body["error"]["message"].lower()


def test_price_model_corrupt_artifact_returns_503(engine: object, tmp_path: Path) -> None:
    """Corrupt joblib bytes must be reported as unavailable, not crash."""
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    artifacts = tmp_path / "corrupt-artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "price_model.joblib").write_bytes(b"this is not a joblib file")

    corrupt = Settings(
        artifacts_dir=artifacts,
        images_dir=tmp_path / "images",
        database_url=f"sqlite:///{tmp_path / 'corrupt.db'}",
        _env_file=None,
    )
    with TestClient(create_app(corrupt)) as client:
        response = client.post("/api/price/predict", json={"category": "books"})
        assert response.status_code == 503


def test_price_model_metadata_is_reported(price_client: TestClient) -> None:
    body = price_client.post("/api/price/predict", json=valid_price_payload()).json()
    assert body["model_version"] == "price-gbr-v1"


def test_training_report_has_real_metrics(tmp_path: Path) -> None:
    """Training produces genuine metrics stored as JSON."""
    frame = generate_training_frame(n_samples=600, seed=7)
    pipeline, report = train_model(frame)
    assert report.n_train + report.n_test == 600
    assert report.mae >= 0
    assert report.rmse >= 0
    assert report.r2 <= 1.0

    out = tmp_path / "model.joblib"
    save_model(pipeline, out, report.to_dict())
    stored = json.loads(out.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert stored["mae"] == pytest.approx(round(report.mae, 4), abs=1e-9)
    assert stored["random_state"] == 42
