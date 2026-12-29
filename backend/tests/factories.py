"""Test data factories.

Kept separate from application data: everything created here lives inside the
pytest-managed temporary database.
"""

from __future__ import annotations

from itertools import count

from sqlalchemy.orm import Session

from app.ml.price_model import BRANDS, CATEGORIES
from app.models import Interaction, Product, User

DEFAULT_CATEGORIES = list(CATEGORIES)
DEFAULT_BRANDS = list(BRANDS)


class FactoryBundle:
    """Create consistent test records without duplicating setup code."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self._sku_counter = count(1)
        self._name_counter = count(1)
        self._user_counter = count(1)

    # -- products ----------------------------------------------------------
    def make_product(self, **overrides: object) -> Product:
        index = next(self._sku_counter)
        values: dict[str, object] = {
            "sku": f"TEST-{index:04d}",
            "name": f"Test Product {next(self._name_counter)}",
            "description": "A product created by the test factories.",
            "category": DEFAULT_CATEGORIES[index % len(DEFAULT_CATEGORIES)],
            "brand": DEFAULT_BRANDS[index % len(DEFAULT_BRANDS)],
            "price": 49.99 + index,
            "rating": 4.0,
            "num_reviews": 10,
            "weight_kg": 1.5,
            "warranty_months": 12,
            "image_path": None,
        }
        values.update(overrides)
        product = Product(**values)  # type: ignore[arg-type]
        self.session.add(product)
        self.session.flush()
        return product

    def make_products(self, n: int, **overrides: object) -> list[Product]:
        return [self.make_product(**overrides) for _ in range(n)]

    def make_searchable_products(self) -> list[Product]:
        """Catalogue with distinct, predictable text for search tests."""
        specs = [
            ("wireless headphones", "electronics", "acme", 129.0),
            ("wired headphones", "electronics", "voltix", 79.0),
            ("running shoes", "fashion", "nordic", 99.0),
            ("yoga mat", "sports", "terra", 29.0),
            ("espresso machine", "home", "lumen", 249.0),
            ("face cream", "beauty", "generic", 19.0),
        ]
        products = []
        for name, category, brand, price in specs:
            products.append(
                self.make_product(
                    sku=f"SEARCH-{len(products) + 1:03d}",
                    name=name.title(),
                    description=f"{name} for tests",
                    category=category,
                    brand=brand,
                    price=price,
                )
            )
        return products

    # -- users / interactions ---------------------------------------------
    def make_user(self, external_id: str | None = None) -> User:
        if external_id is None:
            external_id = f"test-user-{next(self._user_counter):03d}"
        user = User(external_id=external_id)
        self.session.add(user)
        self.session.flush()
        return user

    def make_users(self, n: int) -> list[User]:
        return [self.make_user(f"user-{i}") for i in range(1, n + 1)]

    def make_interaction(
        self, user: User, product: Product, kind: str = "view", weight: float = 1.0
    ) -> Interaction:
        interaction = Interaction(user_id=user.id, product_id=product.id, kind=kind, weight=weight)
        self.session.add(interaction)
        self.session.flush()
        return interaction

    def make_interactions(self) -> list[Interaction]:
        """Deterministic interaction graph for recommender tests.

        * user-1: likes products 1 and 2 (purchases)
        * user-2: likes product 2 (click) and product 3 (view)
        * user-3: no interactions (cold start)
        """
        from sqlalchemy import select

        products = list(self.session.scalars(select(Product).order_by(Product.id)).all())
        users = list(self.session.scalars(select(User).order_by(User.id)).all())
        if len(products) < 3 or len(users) < 3:
            raise RuntimeError("make_interactions needs at least 3 products and 3 users")

        created = [
            self.make_interaction(users[0], products[0], "purchase", 4.0),
            self.make_interaction(users[0], products[1], "purchase", 4.0),
            self.make_interaction(users[1], products[1], "click", 2.0),
            self.make_interaction(users[1], products[2], "view", 1.0),
        ]
        return created

    def commit(self) -> None:
        self.session.commit()
