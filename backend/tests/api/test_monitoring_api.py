"""API tests for system/pipeline monitoring endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.repositories import PipelineRunRepository, PricePredictionRepository


# -- summary ---------------------------------------------------------------
def test_summary_on_empty_database(client: TestClient) -> None:
    body = client.get("/api/monitoring/summary").json()
    assert body["pipeline"] == {
        "total_runs": 0,
        "successful_runs": 0,
        "failed_runs": 0,
        "last_run_status": None,
        "last_run_finished_at": None,
    }
    assert body["price_predictions_total"] == 0
    assert body["pricing_simulations_total"] == 0
    assert set(body["models"]) == {
        "price_model",
        "visual_index_vectors",
        "semantic_index_products",
        "visual_encoder",
        "vector_index_backend",
    }
    assert body["models"]["price_model"] in ("available", "unavailable")


def test_summary_counts_recorded_activity(client: TestClient, session) -> None:
    from datetime import UTC, datetime

    PipelineRunRepository(session).record(
        source="seed.csv",
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
        success=True,
        stage="load",
        error=None,
        quality={"passed": True},
        load_stats={"inserted": 3},
    )
    PricePredictionRepository(session).record(
        product_id=None,
        input_features={"category": "books"},
        predicted_price=12.5,
        model_version="test",
    )
    session.commit()

    body = client.get("/api/monitoring/summary").json()
    assert body["pipeline"]["total_runs"] == 1
    assert body["pipeline"]["successful_runs"] == 1
    assert body["pipeline"]["failed_runs"] == 0
    assert body["pipeline"]["last_run_status"] == "success"
    assert body["price_predictions_total"] == 1


def test_summary_reflects_price_prediction_endpoint(client: TestClient) -> None:
    """Predictions served by /api/price/predict show up in monitoring."""
    response = client.post("/api/price/predict", json={"category": "books"})
    assert response.status_code == 200
    body = client.get("/api/monitoring/summary").json()
    assert body["price_predictions_total"] == 1


# -- pipeline run history --------------------------------------------------
def _record_runs(session, count: int, *, successes: int) -> None:
    from datetime import UTC, datetime

    repo = PipelineRunRepository(session)
    for index in range(count):
        repo.record(
            source=f"file-{index}.csv",
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
            success=index < successes,
            stage="load" if index < successes else "validate",
            error=None if index < successes else "SchemaError: missing column",
            quality={},
            load_stats={},
        )
    session.commit()


def test_pipeline_runs_empty_page(client: TestClient) -> None:
    body = client.get("/api/monitoring/pipeline-runs").json()
    assert body == {
        "items": [],
        "total": 0,
        "page": 1,
        "page_size": 20,
        "pages": 0,
    }


def test_pipeline_runs_lists_newest_first(client: TestClient, session) -> None:
    _record_runs(session, 3, successes=2)
    body = client.get("/api/monitoring/pipeline-runs").json()
    assert body["total"] == 3
    sources = [item["source"] for item in body["items"]]
    assert sources == ["file-2.csv", "file-1.csv", "file-0.csv"]
    statuses = [item["success"] for item in body["items"]]
    assert statuses == [False, True, True]


def test_pipeline_runs_pagination(client: TestClient, session) -> None:
    _record_runs(session, 3, successes=3)
    body = client.get("/api/monitoring/pipeline-runs?page=2&page_size=2").json()
    assert body["page"] == 2
    assert body["pages"] == 2
    assert len(body["items"]) == 1
    assert body["total"] == 3


@pytest.mark.parametrize("query", ["page=0", "page_size=0", "page_size=1000"])
def test_pipeline_runs_invalid_pagination(client: TestClient, query: str) -> None:
    assert client.get(f"/api/monitoring/pipeline-runs?{query}").status_code == 422


# -- observability middleware ----------------------------------------------
def test_every_response_carries_request_id(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.headers.get("X-Request-ID")


def test_client_supplied_request_id_is_echoed(client: TestClient) -> None:
    response = client.get("/api/health", headers={"X-Request-ID": "trace-abc-123"})
    assert response.headers["X-Request-ID"] == "trace-abc-123"


def test_request_logging_emits_structured_record(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    with caplog.at_level(logging.INFO, logger="app.request"):
        client.get("/api/health")
    record = next(r for r in caplog.records if r.name == "app.request")
    assert record.method == "GET"
    assert record.path == "/api/health"
    assert record.status_code == 200
    assert isinstance(record.duration_ms, float)
    assert record.request_id
