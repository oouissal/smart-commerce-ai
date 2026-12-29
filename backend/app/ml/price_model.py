"""Price prediction model: training, persistence and inference.

The model is a scikit-learn :class:`~sklearn.pipeline.Pipeline` combining
one-hot encoding of categorical features (``handle_unknown="ignore"`` so unseen
categories at inference time never crash) with standardised numeric features
fed into a gradient-boosting regressor.

Leakage prevention: the dataset is split into train/test **before** any
preprocessing is fitted, and the test split is never used for fitting. The
split uses a fixed ``random_state`` so experiments are reproducible.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.errors import ServiceUnavailableError

logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["category", "brand"]
NUMERIC_FEATURES = ["rating", "num_reviews", "weight_kg", "warranty_months"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

CATEGORIES = [
    "electronics",
    "fashion",
    "home",
    "sports",
    "beauty",
    "toys",
    "books",
    "grocery",
]
BRANDS = ["acme", "nordic", "voltix", "lumen", "terra", "generic"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_VERSION = "price-gbr-v1"

# Documented business constraints enforced at inference time.
MIN_PRICE = 0.01
MAX_PRICE = 100_000.0


@dataclass
class TrainingReport:
    """Real metrics computed on the held-out test split."""

    model_version: str = MODEL_VERSION
    n_samples: int = 0
    n_train: int = 0
    n_test: int = 0
    mae: float = 0.0
    rmse: float = 0.0
    r2: float = 0.0
    random_state: int = RANDOM_STATE
    test_size: float = TEST_SIZE
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "n_samples": self.n_samples,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "r2": round(self.r2, 4),
            "random_state": self.random_state,
            "test_size": self.test_size,
            "split": "train_test_split (held-out test set, never fitted)",
            "leakage_prevention": "preprocessing fitted on train split only",
            **self.extra,
        }


def generate_training_frame(n_samples: int = 2000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a deterministic synthetic catalogue with a learnable price signal."""
    rng = np.random.default_rng(seed)
    categories = rng.choice(CATEGORIES, size=n_samples)
    brands = rng.choice(BRANDS, size=n_samples)
    ratings = np.clip(rng.normal(4.0, 0.6, n_samples), 0.0, 5.0).round(1)
    reviews = np.clip(rng.poisson(40, n_samples), 0, None)
    weights = np.clip(rng.lognormal(0.0, 0.8, n_samples), 0.05, 60.0).round(2)
    warranty = rng.choice([0, 6, 12, 24, 36], size=n_samples)

    category_base = {
        "electronics": 320.0,
        "fashion": 70.0,
        "home": 120.0,
        "sports": 90.0,
        "beauty": 40.0,
        "toys": 45.0,
        "books": 18.0,
        "grocery": 12.0,
    }
    brand_mult = {
        "acme": 1.25,
        "nordic": 1.10,
        "voltix": 1.35,
        "lumen": 1.15,
        "terra": 1.00,
        "generic": 0.85,
    }

    base = np.array([category_base[str(c)] for c in categories])
    mult = np.array([brand_mult[str(b)] for b in brands])
    price = (
        base
        * mult
        * (0.6 + 0.12 * ratings)
        * (1.0 + np.log1p(reviews) * 0.05)
        * (1.0 + weights * 0.03)
        * (1.0 + warranty * 0.01)
    )
    noise = rng.lognormal(0.0, 0.12, n_samples)
    price = (price * noise).round(2)

    return pd.DataFrame(
        {
            "category": categories,
            "brand": brands,
            "rating": ratings,
            "num_reviews": reviews.astype(int),
            "weight_kg": weights,
            "warranty_months": warranty.astype(int),
            "price": price,
        }
    )


def build_pipeline() -> Pipeline:
    """Create the unfitted inference pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    regressor = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.08,
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("regress", regressor)])


def train_model(
    frame: pd.DataFrame, *, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> tuple[Pipeline, TrainingReport]:
    """Fit the pipeline on the training split and evaluate on the held-out test split."""
    missing = [col for col in [*FEATURE_COLUMNS, "price"] if col not in frame.columns]
    if missing:
        raise ValueError(f"training frame is missing columns: {missing}")
    if len(frame) < 20:
        raise ValueError("not enough samples to train")

    features = frame[FEATURE_COLUMNS]
    target = frame["price"]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    report = TrainingReport(
        n_samples=len(frame),
        n_train=len(x_train),
        n_test=len(x_test),
        mae=float(mean_absolute_error(y_test, predictions)),
        rmse=float(np.sqrt(mean_squared_error(y_test, predictions))),
        r2=float(r2_score(y_test, predictions)),
        random_state=random_state,
        test_size=test_size,
    )
    return pipeline, report


def save_model(pipeline: Pipeline, path: Path, metadata: dict[str, Any]) -> None:
    """Persist the fitted pipeline and its metadata document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    metadata_path = path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def load_model(path: Path) -> Pipeline:
    """Load a fitted pipeline from disk.

    Raises :class:`FileNotFoundError` when the artifact does not exist and
    :class:`ValueError` when it cannot be deserialised.
    """
    if not path.is_file():
        raise FileNotFoundError(f"price model artifact not found: {path}")
    try:
        model = joblib.load(path)
    except Exception as exc:  # joblib may raise many types
        raise ValueError(f"price model artifact is unreadable: {exc}") from exc
    if not isinstance(model, Pipeline):
        raise ValueError("price model artifact is not a scikit-learn Pipeline")
    return model


class PricePredictor:
    """Load-once predictor enforcing the documented business constraints."""

    def __init__(
        self, model_path: Path, *, min_price: float = MIN_PRICE, max_price: float = MAX_PRICE
    ) -> None:
        self._model_path = model_path
        self._min_price = min_price
        self._max_price = max_price
        self._model: Pipeline | None = None
        self._metadata: dict[str, Any] = {}

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def load(self) -> None:
        """Load the artifact; raise :class:`ServiceUnavailableError` if unusable.

        Failure details are logged server-side only: the API response must
        never disclose internal file-system paths to clients.
        """
        try:
            self._model = load_model(self._model_path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            logger.error("Failed to load price model from %s: %s", self._model_path, exc)
            raise ServiceUnavailableError(
                "Price model is unavailable. "
                "Run 'python scripts/train_price_model.py' to train it."
            ) from exc
        meta_path = self._model_path.with_suffix(".metadata.json")
        if meta_path.is_file():
            try:
                self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._metadata = {"model_version": "unknown"}
        else:
            self._metadata = {"model_version": "unknown"}

    def predict(self, features: dict[str, Any]) -> float:
        """Predict a price for ``features``.

        Raises :class:`ServiceUnavailableError` when the model is not loaded,
        :class:`ValueError` when required features are missing, and guarantees
        a finite result inside ``[min_price, max_price]``.
        """
        if self._model is None:
            raise ServiceUnavailableError(
                "Price model is not loaded. Run 'python scripts/train_price_model.py' first."
            )
        missing = [col for col in FEATURE_COLUMNS if col not in features]
        if missing:
            raise ValueError(f"missing features: {missing}")

        frame = pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        raw = float(self._model.predict(frame)[0])
        if not np.isfinite(raw):
            raise ValueError("model produced a non-finite prediction")
        return float(min(max(raw, self._min_price), self._max_price))

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[float]:
        return [self.predict(row) for row in rows]
