"""Request-body size limit tests (413 with the standard error envelope).

Two layers are covered: a declared ``Content-Length`` over the limit is
refused before reading, and streamed (chunked) bodies are aborted as soon
as the cumulative size crosses the limit.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from app.config import Settings
from app.errors import PayloadTooLargeError
from app.main import create_app

LIMIT = 2048


@pytest.fixture()
def small_body_client(engine: object, shared_artifacts: Path) -> Iterator[TestClient]:
    """Client whose app rejects bodies over 2 KiB."""
    settings = Settings(
        max_upload_bytes=LIMIT,
        artifacts_dir=shared_artifacts,
        _env_file=None,
    )
    application = create_app(settings)
    with TestClient(application) as client:
        yield client


def _expect_413(response: Response) -> None:
    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == PayloadTooLargeError.code
    assert error["details"]["limit"] == LIMIT


def test_declared_oversized_body_is_rejected(small_body_client: TestClient) -> None:
    """Content-Length over the limit: refused before reading the body."""
    response = small_body_client.post(
        "/api/v1/products",
        content=b"x" * (LIMIT * 2),
        headers={"content-type": "application/json"},
    )
    _expect_413(response)


def test_streamed_oversized_body_is_rejected(small_body_client: TestClient) -> None:
    """No trustworthy Content-Length (chunked): aborted mid-stream."""

    def chunks() -> Iterator[bytes]:
        for _ in range((LIMIT * 2) // 512 + 1):
            yield b"y" * 512

    response = small_body_client.post(
        "/api/v1/search/semantic",
        content=chunks(),
        headers={"content-type": "application/json"},
    )
    _expect_413(response)


def test_oversized_upload_is_rejected(small_body_client: TestClient) -> None:
    """Multipart uploads are subject to the same cap."""
    response = small_body_client.post(
        "/api/v1/search/visual",
        files={"file": ("big.png", b"\x89PNG" + b"z" * (LIMIT * 2), "image/png")},
    )
    _expect_413(response)


def test_bodies_under_the_limit_still_work(small_body_client: TestClient) -> None:
    body = {"sku": "BODY-1", "name": "Small", "category": "home", "price": 5.0}
    assert small_body_client.post("/api/v1/products", json=body).status_code == 201
    assert small_body_client.get("/api/v1/products").status_code == 200


def test_413_is_json_not_html(small_body_client: TestClient) -> None:
    response = small_body_client.post(
        "/api/v1/products",
        content=b"z" * (LIMIT * 2),
        headers={"content-type": "application/json"},
    )
    assert response.headers["content-type"].startswith("application/json")
