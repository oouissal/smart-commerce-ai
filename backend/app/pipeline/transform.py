"""ETL stage 3 — transform validated data into load-ready records."""

from __future__ import annotations

import pandas as pd

from app.pipeline.errors import TransformError


def transform(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalise a validated frame.

    * string columns are stripped and lower-cased where appropriate;
    * prices are rounded to 2 decimals, ratings to 1;
    * numeric columns are cast to their canonical dtypes;
    * a derived ``price_bucket`` column is added;
    * rows are sorted by ``sku`` for deterministic, idempotent loads.
    """
    if frame.empty:
        return frame.copy()

    try:
        out = frame.copy()
        for column in ("sku", "name", "category", "brand"):
            if column in out.columns:
                out[column] = out[column].astype(str).str.strip()
        out["category"] = out["category"].str.lower()
        out["brand"] = out["brand"].str.lower()
        if "description" in out.columns:
            out["description"] = out["description"].fillna("").astype(str).str.strip()

        out["price"] = out["price"].astype(float).round(2)
        out["rating"] = out["rating"].astype(float).round(1)
        out["num_reviews"] = out["num_reviews"].astype(int)
        out["weight_kg"] = out["weight_kg"].astype(float).round(3)
        out["warranty_months"] = out["warranty_months"].astype(int)

        out["price_bucket"] = pd.cut(
            out["price"],
            bins=[0, 25, 100, 500, float("inf")],
            labels=["budget", "standard", "premium", "luxury"],
            right=True,
            include_lowest=True,
        ).astype(str)

        out = out.sort_values("sku", kind="mergesort").reset_index(drop=True)
    except (TypeError, ValueError) as exc:
        raise TransformError(f"Transformation failed: {exc}") from exc

    return out
