"""Run the ETL pipeline from the command line.

Usage::

    python scripts/run_pipeline.py [--source data/raw/products.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.db import create_tables, session_scope
from app.pipeline.run import run_pipeline

DEFAULT_SOURCE = BACKEND_DIR.parent / "data" / "raw" / "products.csv"
DEFAULT_REPORT_DIR = BACKEND_DIR.parent / "artifacts" / "reports"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--no-commit", action="store_true")
    args = parser.parse_args()

    create_tables()
    with session_scope() as session:
        report = run_pipeline(
            args.source,
            session,
            report_dir=args.report_dir,
            commit=not args.no_commit,
        )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
