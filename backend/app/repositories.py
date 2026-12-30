"""Repository layer: all SQL lives here."""

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.errors import NotFoundError
from app.models import (
    Interaction,
    PipelineRun,
    PricePrediction,
    PricingSimulation,
    Product,
    User,
)


class ProductRepository:
    """CRUD + filtering for products."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, **kwargs: object) -> Product:
        product = Product(**kwargs)
        self._session.add(product)
        self._session.flush()
        return product

    def get(self, product_id: int) -> Product:
        product = self._session.get(Product, product_id)
        if product is None:
            raise NotFoundError(f"Product {product_id} not found")
        return product

    def get_by_sku(self, sku: str) -> Product | None:
        """Look up a product by SKU (case-insensitive)."""
        return self._session.scalar(
            select(Product).where(func.lower(Product.sku) == sku.strip().lower())
        )

    def update(self, product: Product, changes: dict[str, object]) -> Product:
        for key, value in changes.items():
            if value is not None:
                setattr(product, key, value)
        self._session.flush()
        return product

    def delete(self, product: Product) -> None:
        self._session.delete(product)
        self._session.flush()

    @staticmethod
    def _filtered(
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        search: str | None = None,
        brand: str | None = None,
    ) -> Select[tuple[Product]]:
        stmt = select(Product)
        if category:
            stmt = stmt.where(Product.category == category)
        if brand:
            stmt = stmt.where(Product.brand == brand)
        if min_price is not None:
            stmt = stmt.where(Product.price >= min_price)
        if max_price is not None:
            stmt = stmt.where(Product.price <= max_price)
        if search:
            pattern = f"%{search.strip()}%"
            stmt = stmt.where(Product.name.ilike(pattern))
        return stmt

    def list_page(
        self,
        *,
        page: int = 1,
        page_size: int = 12,
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        search: str | None = None,
        brand: str | None = None,
        sort: str = "id",
    ) -> tuple[list[Product], int]:
        stmt = self._filtered(category, min_price, max_price, search, brand)
        total = int(self._session.scalar(select(func.count()).select_from(stmt.subquery())) or 0)

        order_map = {
            "id": Product.id,
            "price": Product.price,
            "-price": Product.price.desc(),
            "name": Product.name,
            "-name": Product.name.desc(),
            "rating": Product.rating.desc(),
        }
        order_col = order_map.get(sort, Product.id)
        stmt = stmt.order_by(order_col, Product.id).offset((page - 1) * page_size).limit(page_size)
        return list(self._session.scalars(stmt).all()), total

    def all(self) -> list[Product]:
        return list(self._session.scalars(select(Product).order_by(Product.id)).all())

    def list_matching(
        self,
        *,
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
    ) -> list[Product]:
        """All products matching the filters, without pagination.

        Used by semantic search, which must rank the *entire* candidate set:
        capping at ``max_page_size`` silently dropped matching products from
        the ranking (R4). Deterministic order by id for reproducible ties.
        """
        stmt = self._filtered(category, min_price, max_price).order_by(Product.id)
        return list(self._session.scalars(stmt).all())

    def categories(self) -> list[str]:
        rows = self._session.scalars(select(Product.category).distinct().order_by(Product.category))
        return list(rows.all())

    def exists(self, product_id: int) -> bool:
        return self._session.get(Product, product_id) is not None


class UserRepository:
    """Users and their interaction history."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get(self, user_id: int) -> User | None:
        return self._session.get(User, user_id)

    def create(self, external_id: str) -> User:
        user = User(external_id=external_id)
        self._session.add(user)
        self._session.flush()
        return user

    def interactions_for(self, user_id: int) -> list[Interaction]:
        stmt = select(Interaction).where(Interaction.user_id == user_id)
        return list(self._session.scalars(stmt).all())

    def all_interactions(self) -> list[Interaction]:
        return list(self._session.scalars(select(Interaction)).all())

    def all_users(self) -> list[User]:
        return list(self._session.scalars(select(User).order_by(User.id)).all())


class AnalyticsRepository:
    """Aggregated statistics for the dashboard."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def counts(self) -> dict[str, int]:
        products = int(self._session.scalar(select(func.count(Product.id))) or 0)
        users = int(self._session.scalar(select(func.count(User.id))) or 0)
        interactions = int(self._session.scalar(select(func.count(Interaction.id))) or 0)
        return {"products": products, "users": users, "interactions": interactions}

    def price_stats(self) -> dict[str, float]:
        row = self._session.execute(
            select(
                func.avg(Product.price),
                func.min(Product.price),
                func.max(Product.price),
            )
        ).one()
        average, minimum, maximum = row
        return {
            "average": float(average or 0.0),
            "min": float(minimum or 0.0),
            "max": float(maximum or 0.0),
        }

    def category_breakdown(self) -> list[tuple[str, int, float]]:
        rows = self._session.execute(
            select(
                Product.category,
                func.count(Product.id),
                func.avg(Product.price),
            )
            .group_by(Product.category)
            .order_by(func.count(Product.category).desc(), Product.category)
        ).all()
        return [(str(cat), int(cnt), float(avg or 0.0)) for cat, cnt, avg in rows]

    def top_products(self, limit: int = 5) -> list[Product]:
        stmt = (
            select(Product)
            .order_by(Product.rating.desc(), Product.num_reviews.desc(), Product.id)
            .limit(limit)
        )
        return list(self._session.scalars(stmt).all())


class PipelineRunRepository:
    """Persisted ETL run history."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def record(self, **kwargs: object) -> PipelineRun:
        run = PipelineRun(**kwargs)
        self._session.add(run)
        self._session.flush()
        return run

    def page(self, page: int, page_size: int) -> tuple[list[PipelineRun], int]:
        total = int(self._session.scalar(select(func.count(PipelineRun.id))) or 0)
        stmt = (
            select(PipelineRun)
            .order_by(PipelineRun.started_at.desc(), PipelineRun.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(self._session.scalars(stmt).all()), total

    def stats(self) -> dict[str, int | str | None]:
        total = int(self._session.scalar(select(func.count(PipelineRun.id))) or 0)
        succeeded = int(
            self._session.scalar(
                select(func.count(PipelineRun.id)).where(PipelineRun.success.is_(True))
            )
            or 0
        )
        last = self._session.scalar(select(PipelineRun).order_by(PipelineRun.id.desc()).limit(1))
        return {
            "total_runs": total,
            "successful_runs": succeeded,
            "failed_runs": total - succeeded,
            "last_run_status": ("success" if last.success else "failed") if last else None,
            "last_run_finished_at": last.finished_at.isoformat() if last else None,
        }


class PricePredictionRepository:
    """Audit trail of served price predictions."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def record(self, **kwargs: object) -> PricePrediction:
        prediction = PricePrediction(**kwargs)
        self._session.add(prediction)
        self._session.flush()
        return prediction

    def count(self) -> int:
        return int(self._session.scalar(select(func.count(PricePrediction.id))) or 0)


class PricingSimulationRepository:
    """Persisted pricing simulations."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def record(self, **kwargs: object) -> PricingSimulation:
        simulation = PricingSimulation(**kwargs)
        self._session.add(simulation)
        self._session.flush()
        return simulation

    def get(self, simulation_id: int) -> PricingSimulation:
        simulation = self._session.get(PricingSimulation, simulation_id)
        if simulation is None:
            raise NotFoundError(f"Simulation {simulation_id} not found")
        return simulation

    def page(self, page: int, page_size: int) -> tuple[list[PricingSimulation], int]:
        total = int(self._session.scalar(select(func.count(PricingSimulation.id))) or 0)
        stmt = (
            select(PricingSimulation)
            .order_by(PricingSimulation.created_at.desc(), PricingSimulation.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(self._session.scalars(stmt).all()), total

    def count(self) -> int:
        return int(self._session.scalar(select(func.count(PricingSimulation.id))) or 0)
