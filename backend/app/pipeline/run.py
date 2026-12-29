"""ETL orchestrator: extract -> validate -> transform -> load."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.pipeline.extract import extract
from app.pipeline.load import LoadStats, load
from app.pipeline.transform import transform
from app.pipeline.validate import validate


@dataclass
class PipelineReport:
    """Full record of one pipeline execution."""

    source: str
    started_at: str = ""
    finished_at: str = ""
    success: bool = False
    stage: str = "extract"
    error: str | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    load_stats: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "success": self.success,
            "stage": self.stage,
            "error": self.error,
            "quality": self.quality,
            "load_stats": self.load_stats,
        }

    def save(self, path: str | Path) -> Path:
        """Persist the report as pretty-printed JSON (versioned by timestamp)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return target


def run_pipeline(
    source: str | Path,
    session: Session,
    *,
    report_dir: str | Path | None = None,
    commit: bool = True,
) -> PipelineReport:
    """Execute the full ETL pipeline.

    The load stage is transactional: on any failure the session is rolled
    back so a partial run never leaves the database inconsistent. When
    ``commit`` is False the caller controls the transaction (used by tests).
    """
    report = PipelineReport(source=str(source), started_at=datetime.now(UTC).isoformat())

    try:
        report.stage = "extract"
        raw = extract(source)

        report.stage = "validate"
        cleaned, quality = validate(raw)
        report.quality = quality.to_dict()

        report.stage = "transform"
        ready = transform(cleaned)

        report.stage = "load"
        stats: LoadStats = load(session, ready)
        report.load_stats = stats.to_dict()

        if commit:
            session.commit()
        report.success = True
    except Exception as exc:
        session.rollback()
        report.success = False
        report.error = f"{type(exc).__name__}: {exc}"
        report.finished_at = datetime.now(UTC).isoformat()
        if report_dir is not None:
            _write_report(report, report_dir)
        raise

    report.finished_at = datetime.now(UTC).isoformat()
    if report_dir is not None:
        _write_report(report, report_dir)
    return report


def _write_report(report: PipelineReport, report_dir: str | Path) -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    report.save(Path(report_dir) / f"pipeline_{stamp}.json")
