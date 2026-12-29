"""Train the price model and store real evaluation metrics.

The dataset is split into train/test **before** fitting (no leakage), the
test split is only used for the reported metrics, and every artifact is
written under ``artifacts/`` together with a metadata JSON document.

Usage::

    python scripts/train_price_model.py [--samples 2000]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.ml.price_model import (
    FEATURE_COLUMNS,
    MODEL_VERSION,
    generate_training_frame,
    save_model,
    train_model,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    settings = get_settings()
    out_path = args.out or settings.price_model_path

    frame = generate_training_frame(n_samples=args.samples, seed=args.seed)
    pipeline, report = train_model(frame)

    metadata = report.to_dict()
    metadata.update(
        {
            "trained_at": datetime.now(UTC).isoformat(),
            "dataset": "synthetic",
            "dataset_seed": args.seed,
            "features": list(FEATURE_COLUMNS),
        }
    )
    save_model(pipeline, out_path, metadata)

    report_path = out_path.parent / "reports" / f"{MODEL_VERSION}_metrics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(metadata, indent=2, sort_keys=True))
    print(f"model saved to {out_path}")
    print(f"metrics saved to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
