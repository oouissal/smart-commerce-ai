"""Evaluate the trained price model on its documented held-out test set.

Test set & no-leakage protocol (documented):
  * The synthetic frame is regenerated with the training seed
    (``seed=42``, 2000 rows) so the split is identical to the one used in
    ``scripts/train_price_model.py``.
  * ``train_test_split(test_size=0.2, random_state=42)`` reproduces the
    held-out test indices; the model was fitted on the train half only, so
    these rows were never seen during fitting.
  * Metrics are computed *only* on the test half: MAE, RMSE, R^2.

Usage:
    python scripts/evaluate_price_model.py [--seed 42] [--out-dir ../artifacts/reports]

Report: ``price_model_eval_v1_<date>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.ml.price_model import (
    FEATURE_COLUMNS,
    generate_training_frame,
    load_model,
)

REPORT_VERSION = "price-model-eval-v1"
N_SAMPLES = 2000
TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir", type=Path, default=BACKEND_DIR.parent / "artifacts" / "reports"
    )
    args = parser.parse_args()

    settings = get_settings()
    model_path = settings.price_model_path
    if not model_path.is_file():
        print(f"ERROR: model artifact not found at {model_path}.")
        print("Run 'python scripts/train_price_model.py' first.")
        return 1

    model = load_model(model_path)

    frame = generate_training_frame(n_samples=N_SAMPLES, seed=args.seed)
    train_frame, test_frame = train_test_split(
        frame, test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE
    )

    x_test = test_frame[FEATURE_COLUMNS]
    y_test = test_frame["price"].to_numpy()
    y_pred = np.asarray(model.predict(x_test))

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    report = {
        "report": REPORT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "model_artifact": model_path.name,
        "test_set": {
            "dataset": "synthetic (app.ml.price_model.generate_training_frame)",
            "n_samples": N_SAMPLES,
            "seed": args.seed,
            "split": f"train_test_split(test_size={TEST_SIZE}, "
            f"random_state={SPLIT_RANDOM_STATE})",
            "n_test": int(len(test_frame)),
            "leakage": "test rows excluded from fitting; preprocessing "
            "(one-hot, scaling) fitted on the train split only",
        },
        "metrics": {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        },
        "prediction_stats": {
            "min": round(float(y_pred.min()), 4),
            "max": round(float(y_pred.max()), 4),
            "mean": round(float(y_pred.mean()), 4),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y%m%d")
    out = args.out_dir / f"{REPORT_VERSION}_{date}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
