"""Unexpected-failure tests: the error contract must survive real bugs.

A handler that raises must still produce the JSON envelope (never plain
text or HTML), must not leak the exception text, and must carry the
correlation id so the logged traceback can be matched to the response.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def failing_client(app: object) -> TestClient:
    """Client that does not re-raise server errors, so we can inspect them."""
    return TestClient(app, raise_server_exceptions=False)  # type: ignore[arg-type]


def test_unhandled_exception_returns_json_envelope(app: object, failing_client: TestClient) -> None:
    registry = app.state.ml  # type: ignore[attr-defined]
    secret = "boom-internal-detail-123"

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(secret)

    # ensure_fresh runs for every FreshRegistry endpoint, seeded or not.
    registry.ensure_fresh = explode  # type: ignore[method-assign]
    with failing_client:
        response = failing_client.get("/api/v1/recommendations")

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["message"]
    # The failure must stay internal.
    assert secret not in response.text
    assert "RuntimeError" not in response.text
    assert "traceback" not in response.text.lower()


def test_unhandled_exception_carries_request_id(app: object, failing_client: TestClient) -> None:
    registry = app.state.ml  # type: ignore[attr-defined]

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("kaboom")

    registry.ensure_fresh = explode  # type: ignore[method-assign]
    with failing_client:
        response = failing_client.get("/api/v1/recommendations")

    assert response.status_code == 500
    assert response.headers.get("X-Request-ID")


def test_unhandled_exception_keeps_cors_headers(app: object, failing_client: TestClient) -> None:
    """500s must stay inside the CORS layer so browser clients can read them.

    Starlette's ServerErrorMiddleware renders unhandled exceptions outside
    every user middleware; the request-logging middleware therefore converts
    exceptions to the envelope itself. Regression guard: a 500 previously
    shipped without ``access-control-allow-origin``.
    """
    registry = app.state.ml  # type: ignore[attr-defined]
    settings = app.state.settings  # type: ignore[attr-defined]
    origin = settings.cors_origin_list[0]

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("kaboom")

    registry.ensure_fresh = explode  # type: ignore[method-assign]
    with failing_client:
        response = failing_client.get("/api/v1/recommendations", headers={"Origin": origin})

    assert response.status_code == 500
    assert response.headers.get("access-control-allow-origin") == origin
    # expose_headers must survive on error responses too.
    assert "x-request-id" in response.headers.get("access-control-expose-headers", "").lower()


def test_unhandled_exception_is_logged_with_context(
    app: object, failing_client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """One ERROR log line with correlation id, path and traceback per 500."""
    registry = app.state.ml  # type: ignore[attr-defined]

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("kaboom")

    registry.ensure_fresh = explode  # type: ignore[method-assign]
    with caplog.at_level(logging.ERROR, logger="app.request"), failing_client:
        response = failing_client.get("/api/v1/recommendations")

    assert response.status_code == 500
    records = [
        record
        for record in caplog.records
        if record.name == "app.request" and record.levelno >= logging.ERROR
    ]
    assert records, "500 must emit an app.request ERROR log line"
    record = records[-1]
    assert record.path == "/api/v1/recommendations"
    assert record.status_code == 500
    assert record.request_id
    assert record.exc_info is not None
    assert record.duration_ms >= 0


def test_client_supplied_request_id_is_echoed_on_errors(client: TestClient) -> None:
    response = client.get("/api/products/999999", headers={"X-Request-ID": "trace-xyz"})
    assert response.status_code == 404
    assert response.headers["X-Request-ID"] == "trace-xyz"


def test_request_id_is_generated_when_absent(client: TestClient) -> None:
    response = client.get("/api/v1/products")
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")


@pytest.mark.parametrize(
    ("method", "path", "expected"),
    [
        # id 0 is inside SQLite's valid range, so it passes validation and
        # misses the row -> 404, while a malformed id fails parsing -> 422.
        ("GET", "/api/v1/products/0", 404),
        ("GET", "/api/products/999999", 404),
        ("POST", "/api/v1/price/predict", 422),
        ("DELETE", "/api/v1/health", 405),
    ],
)
def test_all_failure_modes_stay_json(
    client: TestClient, method: str, path: str, expected: int
) -> None:
    response = client.request(method, path)
    assert response.status_code == expected
    assert response.headers["content-type"].startswith("application/json")
    error = response.json().get("error", {})
    assert error.get("code")
    assert error.get("message")
