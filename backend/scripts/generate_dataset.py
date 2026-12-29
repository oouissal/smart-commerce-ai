"""Generate the synthetic raw catalogue CSV (deterministic, seeded).

Usage::

    python scripts/generate_dataset.py [--rows 60] [--out data/raw/products.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.price_model import BRANDS, CATEGORIES

ADJECTIVES = [
    "premium",
    "compact",
    "wireless",
    "ergonomic",
    "rugged",
    "classic",
    "modern",
    "ultra",
    "smart",
    "eco",
]
NOUNS = {
    "electronics": ["headphones", "speaker", "keyboard", "monitor", "camera"],
    "fashion": ["jacket", "sneakers", "backpack", "watch", "scarf"],
    "home": ["lamp", "kettle", "blanket", "shelf", "blender"],
    "sports": ["yoga mat", "dumbbell", "bicycle helmet", "running belt", "resistance band"],
    "beauty": ["serum", "moisturiser", "shampoo", "face mask", "lip balm"],
    "toys": ["puzzle", "building blocks", "board game", "plush toy", "kite"],
    "books": ["novel", "cookbook", "atlas", "biography", "manual"],
    "grocery": ["coffee beans", "olive oil", "green tea", "honey", "pasta"],
}
DESCRIPTIONS = [
    "High quality product with excellent durability and a long warranty.",
    "Best selling item reviewed by thousands of happy customers.",
    "Lightweight design made from sustainable materials.",
    "Designed for everyday use with a modern finish.",
    "Great value for money with premium components.",
]


def build_frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for i in range(rows):
        category = str(rng.choice(CATEGORIES))
        brand = str(rng.choice(BRANDS))
        noun = str(rng.choice(NOUNS[category]))
        adjective = str(rng.choice(ADJECTIVES))
        price = float(np.round(rng.uniform(5, 900), 2))
        records.append(
            {
                "sku": f"SKU-{i + 1:04d}",
                "name": f"{adjective.title()} {noun.title()} {i + 1}",
                "category": category,
                "brand": brand,
                "price": price,
                "rating": float(np.round(np.clip(rng.normal(4.0, 0.5), 0, 5), 1)),
                "num_reviews": int(rng.poisson(35)),
                "weight_kg": float(np.round(rng.uniform(0.1, 15.0), 2)),
                "warranty_months": int(rng.choice([0, 6, 12, 24])),
                "description": f"{noun.title()} - {rng.choice(DESCRIPTIONS)!s}",
                # No image_path column on purpose: the raw catalogue does not
                # know about locally rendered files, and the loader keeps the
                # stored value when a column is absent. Emitting None here
                # would wipe seed_database.py's links and silently empty the
                # visual search index.
            }
        )
    return pd.DataFrame(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out",
        type=Path,
        default=BACKEND_DIR.parent / "data" / "raw" / "products.csv",
    )
    args = parser.parse_args()

    frame = build_frame(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"wrote {len(frame)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
