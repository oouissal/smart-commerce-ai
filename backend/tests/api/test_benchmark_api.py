"""API tests for the read-only visual-search benchmark endpoint.

Each test points the app at an isolated reports directory so the states
(unavailable / running / failed / completed) can be exercised without
touching the real ``artifacts/reports`` folder.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.benchmark import FAILED_MARKER, REPORT_GLOB, RUNNING_MARKER
from app.config import Settings
from app.main import create_app

#: A minimal but structurally faithful report (the real one is ~5 KB).
SAMPLE_REPORT = {
    "report": "visual-search-bench-v1",
    "generated_at": "2027-01-01T00:18:33+00:00",
    "dataset": {"name": "CIFAR-10", "gallery_size": 10000, "query_size": 2000},
    "combos": {
        "clip+faiss": {
            "quality": {"p_at_k": {"p@1": 0.8905}, "map": 0.8351},
            "index_build_seconds": 0.223,
        }
    },
    "wall_clock_seconds": 1339.8,
}


@pytest.fixture()
def reports_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "reports"
    directory.mkdir()
    return directory


@pytest.fixture()
def bench_client(
    engine: object, database_url: str, tmp_path: Path, shared_artifacts: Path, reports_dir: Path
) -> Iterator[TestClient]:
    """Client whose benchmark endpoint reads only ``reports_dir``."""
    settings = Settings(
        artifacts_dir=shared_artifacts,
        images_dir=tmp_path / "images",
        database_url=database_url,
        registry_fingerprint_ttl_seconds=0,
        image_backend="histogram",
        vector_index_backend="numpy",
        benchmark_reports_dir=reports_dir,
        _env_file=None,
    )
    with TestClient(create_app(settings)) as client:
        yield client


def _write_report(reports_dir: Path, name: str = "visual-search-bench-v1_20270101.json") -> Path:
    path = reports_dir / name
    path.write_text(json.dumps(SAMPLE_REPORT), encoding="utf-8")
    return path


# -- states ----------------------------------------------------------------
def test_unavailable_without_report(bench_client: TestClient) -> None:
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["status"] == "unavailable"
    assert body["report"] is None
    assert "No benchmark report" in body["detail"]
    assert body["report_file"] is None


def test_completed_returns_report_verbatim(bench_client: TestClient, reports_dir: Path) -> None:
    _write_report(reports_dir)
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["status"] == "completed"
    assert body["report"] == SAMPLE_REPORT
    assert body["report_file"] == "visual-search-bench-v1_20270101.json"
    assert body["detail"] is None


def test_completed_picks_newest_report_by_mtime(
    bench_client: TestClient, reports_dir: Path
) -> None:
    _write_report(reports_dir, "visual-search-bench-v1_20261201.json")
    import os
    import time

    newer = _write_report(reports_dir, "visual-search-bench-v1_20270101.json")
    os.utime(newer, (time.time(), time.time()))
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["report_file"] == "visual-search-bench-v1_20270101.json"


def test_running_marker_wins_over_existing_report(
    bench_client: TestClient, reports_dir: Path
) -> None:
    _write_report(reports_dir)
    (reports_dir / RUNNING_MARKER).write_text("started 2027-01-01T01:00:00 pid 42")
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["status"] == "running"
    assert body["report"] is None
    assert "pid 42" in body["detail"]


def test_failed_marker_wins_over_report(bench_client: TestClient, reports_dir: Path) -> None:
    _write_report(reports_dir)
    (reports_dir / FAILED_MARKER).write_text("benchmark exited with code 1")
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["status"] == "failed"
    assert body["report"] is None
    assert "code 1" in body["detail"]


def test_unreadable_report_is_reported_as_failed(
    bench_client: TestClient, reports_dir: Path
) -> None:
    (reports_dir / "visual-search-bench-v1_20270101.json").write_text("{ not json", "utf-8")
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["status"] == "failed"
    assert "unreadable" in body["detail"]


def test_non_object_report_is_failed(bench_client: TestClient, reports_dir: Path) -> None:
    (reports_dir / "visual-search-bench-v1_20270101.json").write_text("[1, 2]", "utf-8")
    body = bench_client.get("/api/benchmark/visual-search").json()
    assert body["status"] == "failed"
    assert "JSON object" in body["detail"]


# -- surface ---------------------------------------------------------------
def test_endpoint_available_on_versioned_and_legacy_paths(
    bench_client: TestClient,
) -> None:
    assert bench_client.get("/api/v1/benchmark/visual-search").status_code == 200
    assert bench_client.get("/api/benchmark/visual-search").status_code == 200


def test_status_carries_request_id_and_timestamp(bench_client: TestClient) -> None:
    response = bench_client.get("/api/benchmark/visual-search")
    assert response.headers.get("X-Request-ID")
    assert response.json()["checked_at"]


def test_report_glob_matches_benchmark_output() -> None:
    """The endpoint looks for exactly the filenames the benchmark writes."""
    from fnmatch import fnmatch

    assert fnmatch("visual-search-bench-v1_20270101.json", REPORT_GLOB)
    assert not fnmatch("price-gbr-v1_metrics.json", REPORT_GLOB)
