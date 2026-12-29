"""ETL stage 4 — load transformed records into the database (idempotent upsert)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Product
from app.pipeline.errors import LoadError

UPSERT_COLUMNS = [
    "name",
    "description",
    "category",
    "brand",
    "price",
    "rating",
    "num_reviews",
    "weight_kg",
    "warranty_months",
    "image_path",
]


@dataclass
class LoadStats:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0

    @property
    def total(self) -> int:
        return self.inserted + self.updated + self.unchanged

    def to_dict(self) -> dict[str, int]:
        return {"inserted": self.inserted, "updated": self.updated, "unchanged": self.unchanged}


def load(session: Session, frame: pd.DataFrame) -> LoadStats:
    """Upsert ``frame`` into ``products`` keyed by ``sku``.

    Running the same input twice therefore produces no duplicate rows:
    existing SKUs are updated in place, new SKUs are inserted.
    """
    stats = LoadStats()
    if frame.empty:
        return stats

    if "sku" not in frame.columns:
        raise LoadError("frame is missing the 'sku' column")

    try:
        records = frame.to_dict(orient="records")
    except Exception as exc:  # pragma: no cover - defensive
        raise LoadError(f"could not serialise records: {exc}") from exc

    existing = {
        str(product.sku).strip().lower(): product
        for product in session.scalars(select(Product)).all()
    }

    for record in records:
        sku = str(record["sku"])
        payload: dict[str, object] = {}
        for col in UPSERT_COLUMNS:
            if col not in record:
                # Absent column: keep whatever the row already has.
                continue
            value = record[col]
            try:
                if value is None or bool(pd.isna(value)):
                    value = None
            except (TypeError, ValueError):  # pragma: no cover - non-scalar guard
                pass
            payload[col] = value

        product = existing.get(sku.strip().lower())
        if product is None:
            product = Product(sku=sku, **payload)
            session.add(product)
            stats.inserted += 1
            continue

        changed = False
        for key, value in payload.items():
            if getattr(product, key) != value:
                setattr(product, key, value)
                changed = True
        if changed:
            stats.updated += 1
        else:
            stats.unchanged += 1

    session.flush()
    return stats
