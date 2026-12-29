"""ETL stage 2 — data quality validation and reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.ml.price_model import CATEGORIES
from app.pipeline.errors import SchemaError

REQUIRED_COLUMNS = [
    "sku",
    "name",
    "category",
    "brand",
    "price",
    "rating",
    "num_reviews",
    "weight_kg",
    "warranty_months",
    "description",
]
OPTIONAL_COLUMNS = ["image_path"]

NUMERIC_COLUMNS = ["price", "rating", "num_reviews", "weight_kg", "warranty_months"]


@dataclass
class DataQualityReport:
    """Machine-readable data quality report for one pipeline run."""

    source_rows: int = 0
    accepted_rows: int = 0
    missing_columns: list[str] = field(default_factory=list)
    rows_with_missing_values: int = 0
    duplicate_skus: int = 0
    invalid_prices: int = 0
    invalid_categories: int = 0
    invalid_ratings: int = 0
    negative_counts: int = 0
    non_numeric_values: int = 0
    dropped_rows: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Quality gate: no structural problems and some usable rows."""
        return (
            not self.missing_columns
            and self.invalid_prices == 0
            and self.invalid_categories == 0
            and self.accepted_rows > 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_rows": self.source_rows,
            "accepted_rows": self.accepted_rows,
            "dropped_rows": self.dropped_rows,
            "missing_columns": list(self.missing_columns),
            "rows_with_missing_values": self.rows_with_missing_values,
            "duplicate_skus": self.duplicate_skus,
            "invalid_prices": self.invalid_prices,
            "invalid_categories": self.invalid_categories,
            "invalid_ratings": self.invalid_ratings,
            "negative_counts": self.negative_counts,
            "non_numeric_values": self.non_numeric_values,
            "warnings": list(self.warnings),
            "passed": self.passed,
        }


def validate(frame: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate a raw frame and drop unusable rows.

    Structural problems (missing required columns) raise
    :class:`SchemaError`. Row-level problems are counted in the report and
    the offending rows are dropped.
    """
    report = DataQualityReport(source_rows=len(frame))

    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        report.missing_columns = missing
        raise SchemaError(
            f"Input is missing required columns: {missing}",
            details={"missing": missing, "required": REQUIRED_COLUMNS},
        )

    working = frame.copy()

    # Coerce numerics; anything unparseable becomes NaN and is dropped.
    for column in NUMERIC_COLUMNS:
        before_na = working[column].isna().sum()
        working[column] = pd.to_numeric(working[column], errors="coerce")
        coerced = int(working[column].isna().sum() - before_na)
        if coerced:
            report.non_numeric_values += coerced

    # Row-level rules.
    missing_mask = working[REQUIRED_COLUMNS].isna().any(axis=1)
    report.rows_with_missing_values = int(missing_mask.sum())

    # SKU uniqueness is case-insensitive: "SKU-001" and "sku-001" collide.
    sku_key = working["sku"].astype(str).str.strip().str.lower()
    duplicate_mask = sku_key.duplicated(keep="last")
    report.duplicate_skus = int(duplicate_mask.sum())

    price_bad = ~(working["price"] > 0)
    report.invalid_prices = int(price_bad.sum())

    category_bad = ~working["category"].astype(str).str.strip().str.lower().isin(CATEGORIES)
    report.invalid_categories = int(category_bad.sum())

    rating_bad = ~working["rating"].between(0, 5)
    report.invalid_ratings = int(rating_bad.sum())

    negative_mask = (
        (working["num_reviews"] < 0)
        | (working["weight_kg"] <= 0)
        | (working["warranty_months"] < 0)
    )
    report.negative_counts = int(negative_mask.sum())

    drop_mask = (
        missing_mask | duplicate_mask | price_bad | category_bad | rating_bad | negative_mask
    )
    cleaned = working[~drop_mask].copy()
    report.dropped_rows = int(drop_mask.sum())
    report.accepted_rows = len(cleaned)

    if report.source_rows == 0:
        report.warnings.append("source dataset is empty")
    if report.dropped_rows:
        report.warnings.append(f"dropped {report.dropped_rows} invalid rows")
    if report.accepted_rows == 0:
        report.warnings.append("no rows survived validation")

    return cleaned, report
