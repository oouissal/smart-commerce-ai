"""Read-only access to the visual-search benchmark report (Phase 2a).

The benchmark itself lives in ``scripts/benchmark_visual_search.py`` and
writes a dated JSON report into the (git-ignored) artifacts directory. This
router only *reads* that report plus two status markers maintained by the
``scripts/run_visual_benchmark.ps1`` runner:

* ``.visual-search-bench.running`` — a run is in progress
* ``.visual-search-bench.failed``  — the last run exited non-zero

It never computes, estimates or fabricates benchmark numbers: ``report`` is
the verbatim file contents.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request

from app.config import Settings
from app.errors import error_responses
from app.schemas import VisualBenchmarkStatus

router = APIRouter(
    prefix="/benchmark",
    tags=["benchmark"],
    responses=error_responses(429, 500),
)

#: Report filename pattern produced by scripts/benchmark_visual_search.py.
REPORT_GLOB = "visual-search-bench-v1_*.json"
#: Status markers written by scripts/run_visual_benchmark.ps1.
RUNNING_MARKER = ".visual-search-bench.running"
FAILED_MARKER = ".visual-search-bench.failed"


def _marker_detail(path: Path) -> str | None:
    """Best-effort read of a marker file's contents."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return text or None


def _latest_report(directory: Path) -> Path | None:
    """Newest report file by modification time, or None when none exist."""
    try:
        candidates = [path for path in directory.glob(REPORT_GLOB) if path.is_file()]
    except OSError:
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _status_for(directory: Path, checked_at: str) -> VisualBenchmarkStatus:
    """Resolve the four benchmark states from files on disk.

    Priority: failed > running > completed > unavailable. The runner script
    clears stale markers before each run, so ``failed`` and ``running`` are
    mutually exclusive in practice.
    """
    failed = directory / FAILED_MARKER
    if failed.is_file():
        return VisualBenchmarkStatus(
            status="failed", detail=_marker_detail(failed), checked_at=checked_at
        )

    running = directory / RUNNING_MARKER
    if running.is_file():
        return VisualBenchmarkStatus(
            status="running", detail=_marker_detail(running), checked_at=checked_at
        )

    report_path = _latest_report(directory)
    if report_path is None:
        return VisualBenchmarkStatus(
            status="unavailable",
            detail=(
                "No benchmark report found. Run scripts/run_visual_benchmark.ps1 "
                "to generate one."
            ),
            checked_at=checked_at,
        )

    try:
        report: Any = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return VisualBenchmarkStatus(
            status="failed",
            detail=f"Report file unreadable: {type(exc).__name__}: {exc}",
            checked_at=checked_at,
        )
    if not isinstance(report, dict):
        return VisualBenchmarkStatus(
            status="failed",
            detail="Report file does not contain a JSON object",
            checked_at=checked_at,
        )

    return VisualBenchmarkStatus(
        status="completed",
        report=report,
        report_file=report_path.name,
        checked_at=checked_at,
    )


@router.get("/visual-search", response_model=VisualBenchmarkStatus)
def visual_search_benchmark(request: Request) -> VisualBenchmarkStatus:
    """Current status of the CIFAR-10 visual-search benchmark.

    Returns ``status`` plus the verbatim report JSON when completed. The
    report directory comes from the running app's settings (``SCA_``
    environment), not the process-wide cached settings, so deployments and
    tests can redirect it.
    """
    settings: Settings = request.app.state.settings
    checked_at = datetime.now(UTC).isoformat()
    return _status_for(settings.benchmark_reports_path, checked_at)
