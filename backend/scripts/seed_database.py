"""Seed the database with products, images, users and interactions.

Usage::

    python scripts/seed_database.py [--products 40] [--users 20]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sqlalchemy import delete

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.db import create_tables, session_scope
from app.ml.price_model import BRANDS, CATEGORIES
from app.ml.synthetic import write_product_image
from app.models import Interaction, Product, User

NOUNS = {
    "electronics": ["headphones", "speaker", "keyboard", "monitor"],
    "fashion": ["jacket", "sneakers", "backpack", "watch"],
    "home": ["lamp", "kettle", "blanket", "shelf"],
    "sports": ["yoga mat", "dumbbell", "helmet", "belt"],
    "beauty": ["serum", "moisturiser", "shampoo", "mask"],
    "toys": ["puzzle", "blocks", "board game", "plush toy"],
    "books": ["novel", "cookbook", "atlas", "biography"],
    "grocery": ["coffee", "olive oil", "green tea", "honey"],
}


def seed(n_products: int, n_users: int, seed: int = 11) -> dict[str, int]:
    settings = get_settings()
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    create_tables()

    rng = np.random.default_rng(seed)

    with session_scope() as session:
        # Wipe previous demo data so the script is idempotent.
        for model in (Interaction, User, Product):
            session.execute(delete(model))

        products: list[Product] = []
        for i in range(n_products):
            category = str(rng.choice(CATEGORIES))
            brand = str(rng.choice(BRANDS))
            noun = str(rng.choice(NOUNS[category]))
            sku = f"SKU-{i + 1:04d}"
            image_rel = f"{sku}.png"
            image_abs = settings.images_dir / image_rel
            write_product_image(image_abs, category, brand, variant=i)

            product = Product(
                sku=sku,
                name=f"{noun.title()} {i + 1}",
                description=f"A {brand} {noun} in the {category} category.",
                category=category,
                brand=brand,
                price=round(float(rng.uniform(5, 900)), 2),
                rating=round(float(np.clip(rng.normal(4.0, 0.5), 0, 5)), 1),
                num_reviews=int(rng.poisson(35)),
                weight_kg=round(float(rng.uniform(0.1, 15.0)), 2),
                warranty_months=int(rng.choice([0, 6, 12, 24])),
                image_path=image_rel,
            )
            session.add(product)
            products.append(product)
        session.flush()

        users = [User(external_id=f"user-{i + 1:03d}") for i in range(n_users)]
        session.add_all(users)
        session.flush()

        interactions = 0
        for user in users:
            # Each user interacts with 3-8 distinct products.
            count = int(rng.integers(3, 9))
            chosen = rng.choice(len(products), size=min(count, len(products)), replace=False)
            for idx in chosen:
                product = products[int(idx)]
                kind = str(rng.choice(["view", "click", "purchase"]))
                session.add(
                    Interaction(
                        user_id=user.id,
                        product_id=product.id,
                        kind=kind,
                        weight={"view": 1.0, "click": 2.0, "purchase": 4.0}[kind],
                    )
                )
                interactions += 1

        session.flush()
        return {
            "products": len(products),
            "users": len(users),
            "interactions": interactions,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=int, default=40)
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    stats = seed(args.products, args.users, args.seed)
    print(f"seeded {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
