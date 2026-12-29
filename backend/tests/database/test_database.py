"""Database layer tests: connection, schema, constraints, transactions."""

from __future__ import annotations

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app import db as db_module
from app.errors import NotFoundError
from app.models import Interaction, Product, User
from app.repositories import (
    AnalyticsRepository,
    ProductRepository,
    UserRepository,
)
from tests.factories import FactoryBundle


# -- connection / schema ---------------------------------------------------
def test_engine_uses_isolated_database(engine: object) -> None:
    url = str(engine.url)  # type: ignore[attr-defined]
    assert "test.db" in url


def test_all_tables_created(engine: object) -> None:
    names = set(inspect(engine).get_table_names())  # type: ignore[arg-type]
    assert {"products", "users", "interactions"} <= names


def test_foreign_keys_are_declared(engine: object) -> None:
    inspector = inspect(engine)  # type: ignore[arg-type]
    fks = inspector.get_foreign_keys("interactions")
    columns = {fk["constrained_columns"][0] for fk in fks}
    assert {"user_id", "product_id"} <= columns
    assert any(fk["referred_table"] == "users" for fk in fks)
    assert any(fk["referred_table"] == "products" for fk in fks)


def test_unique_constraints_declared(engine: object) -> None:
    inspector = inspect(engine)  # type: ignore[arg-type]
    # SQLite materialises single-column `unique=True` as a UNIQUE INDEX...
    product_indexes = inspector.get_indexes("products")
    assert any(ix["unique"] and ix["column_names"] == ["sku"] for ix in product_indexes)
    # ...while composite constraints appear as table-level UNIQUE clauses.
    interaction_uniques = inspector.get_unique_constraints("interactions")
    assert any(
        set(uc["column_names"]) == {"user_id", "product_id", "kind"} for uc in interaction_uniques
    )


def test_indexes_exist_for_lookup_columns(engine: object) -> None:
    inspector = inspect(engine)  # type: ignore[arg-type]
    product_indexes = {tuple(ix["column_names"]) for ix in inspector.get_indexes("products")}
    assert ("sku",) in product_indexes
    assert ("category",) in product_indexes


def test_drop_tables_removes_schema(engine: object) -> None:
    db_module.drop_tables()
    assert inspect(engine).get_table_names() == []  # type: ignore[arg-type]
    db_module.create_tables()  # restore for teardown


# -- CRUD ------------------------------------------------------------------
def test_product_crud_roundtrip(session: Session) -> None:
    repo = ProductRepository(session)
    created = repo.create(sku="CRUD-1", name="Thing", category="home", brand="acme", price=10.0)
    session.commit()

    fetched = repo.get(created.id)
    assert fetched.name == "Thing"

    repo.update(fetched, {"price": 20.0})
    session.commit()
    assert repo.get(created.id).price == 20.0

    repo.delete(fetched)
    session.commit()
    with pytest.raises(NotFoundError):
        repo.get(created.id)


def test_duplicate_sku_violates_unique_constraint(session: Session) -> None:
    repo = ProductRepository(session)
    repo.create(sku="DUP-1", name="A", category="home", brand="x", price=1.0)
    session.flush()
    with pytest.raises(IntegrityError):
        repo.create(sku="DUP-1", name="B", category="home", brand="x", price=1.0)
    session.rollback()


def test_non_null_columns_reject_missing_values(session: Session) -> None:
    repo = ProductRepository(session)
    with pytest.raises(IntegrityError):
        repo.create(sku="NULL-1", name="A", category="home", brand="x", price=None)  # type: ignore[arg-type]
    session.rollback()


def test_foreign_key_constraint_blocks_orphan_interaction(session: Session) -> None:
    """An interaction pointing at a missing user must not persist."""
    user = User(external_id="fk-user")
    product = Product(sku="FK-1", name="P", category="home", brand="x", price=1.0)
    session.add_all([user, product])
    session.flush()

    session.add(Interaction(user_id=999_999, product_id=product.id, kind="view", weight=1.0))
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_cascading_delete_removes_user_interactions(session: Session) -> None:
    factories = FactoryBundle(session)
    product = factories.make_product()
    user = factories.make_user()
    factories.make_interaction(user, product)
    session.commit()

    session.delete(user)
    session.flush()

    remaining = session.query(Interaction).count()
    assert remaining == 0


def test_interaction_unique_constraint(session: Session) -> None:
    factories = FactoryBundle(session)
    product = factories.make_product()
    user = factories.make_user()
    factories.make_interaction(user, product, kind="view")
    session.flush()

    with pytest.raises(IntegrityError):
        factories.make_interaction(user, product, kind="view")
    session.rollback()


def test_get_missing_product_raises_not_found(session: Session) -> None:
    with pytest.raises(NotFoundError) as exc:
        ProductRepository(session).get(4242)
    assert exc.value.status_code == 404
    assert exc.value.code == "not_found"


# -- transactions ----------------------------------------------------------
def test_commit_persists_changes(session: Session, database_url: str) -> None:
    repo = ProductRepository(session)
    repo.create(sku="TX-1", name="A", category="home", brand="x", price=1.0)
    session.commit()

    factory = sessionmaker(bind=db_module.get_engine())
    with factory() as other:
        assert ProductRepository(other).get_by_sku("TX-1") is not None


def test_rollback_discards_changes(session: Session) -> None:
    repo = ProductRepository(session)
    repo.create(sku="TX-2", name="A", category="home", brand="x", price=1.0)
    session.flush()
    session.rollback()

    assert ProductRepository(session).get_by_sku("TX-2") is None


def test_session_scope_commits_on_success(tmp_path) -> None:  # type: ignore[no-untyped-def]
    db_module.configure(f"sqlite:///{tmp_path / 'scope.db'}")
    db_module.create_tables()
    try:
        with db_module.session_scope() as scoped:
            ProductRepository(scoped).create(
                sku="SCOPE-1", name="A", category="home", brand="x", price=1.0
            )
        with db_module.session_scope() as check:
            assert ProductRepository(check).get_by_sku("SCOPE-1") is not None
    finally:
        db_module.drop_tables()


def test_session_scope_rolls_back_on_error(tmp_path) -> None:  # type: ignore[no-untyped-def]
    db_module.configure(f"sqlite:///{tmp_path / 'scope2.db'}")
    db_module.create_tables()
    try:
        with (
            pytest.raises(RuntimeError),
            db_module.session_scope() as scoped,
        ):
            ProductRepository(scoped).create(
                sku="SCOPE-2", name="A", category="home", brand="x", price=1.0
            )
            raise RuntimeError("boom")
        with db_module.session_scope() as check:
            assert ProductRepository(check).get_by_sku("SCOPE-2") is None
    finally:
        db_module.drop_tables()


def test_get_db_closes_session(engine: object) -> None:
    generator = db_module.get_db()
    session = next(generator)
    assert isinstance(session, Session)
    with pytest.raises(StopIteration):
        next(generator)


# -- repositories ----------------------------------------------------------
def test_get_by_sku_is_case_insensitive(session: Session) -> None:
    repo = ProductRepository(session)
    repo.create(sku="MiXeD-1", name="A", category="home", brand="x", price=1.0)
    session.flush()
    assert repo.get_by_sku("mixed-1") is not None
    assert repo.get_by_sku("MIXED-1") is not None


def test_list_page_pagination(session: Session) -> None:
    factories = FactoryBundle(session)
    factories.make_products(25)
    session.commit()
    repo = ProductRepository(session)

    page1, total = repo.list_page(page=1, page_size=10)
    page2, _ = repo.list_page(page=2, page_size=10)
    page3, _ = repo.list_page(page=3, page_size=10)

    assert total == 25
    assert (len(page1), len(page2), len(page3)) == (10, 10, 5)
    ids = [p.id for p in page1 + page2 + page3]
    assert len(ids) == len(set(ids)), "pages must not overlap"


def test_list_page_beyond_range_returns_empty(session: Session) -> None:
    factories = FactoryBundle(session)
    factories.make_products(3)
    repo = ProductRepository(session)
    items, total = repo.list_page(page=99, page_size=10)
    assert items == []
    assert total == 3


def test_list_page_filters_by_price_range(session: Session) -> None:
    factories = FactoryBundle(session)
    for price in (10.0, 50.0, 100.0):
        factories.make_product(price=price)
    repo = ProductRepository(session)
    items, total = repo.list_page(page=1, page_size=10, min_price=20, max_price=80)
    assert total == 1
    assert items[0].price == 50.0


def test_list_page_filters_by_category(session: Session) -> None:
    factories = FactoryBundle(session)
    factories.make_products(3, category="books")
    factories.make_products(2, category="toys")
    repo = ProductRepository(session)
    items, total = repo.list_page(page=1, page_size=10, category="toys")
    assert total == 2
    assert all(p.category == "toys" for p in items)


def test_list_page_search_is_case_insensitive(session: Session) -> None:
    factories = FactoryBundle(session)
    factories.make_product(name="Special Gadget")
    factories.make_product(name="Other Item")
    repo = ProductRepository(session)
    items, total = repo.list_page(page=1, page_size=10, search="gadget")
    assert total == 1
    assert items[0].name == "Special Gadget"


def test_list_page_sorting_price_desc(session: Session) -> None:
    factories = FactoryBundle(session)
    for price in (5.0, 50.0, 500.0):
        factories.make_product(price=price)
    repo = ProductRepository(session)
    items, _ = repo.list_page(page=1, page_size=10, sort="-price")
    assert [p.price for p in items] == [500.0, 50.0, 5.0]


def test_categories_are_unique_and_sorted(session: Session) -> None:
    factories = FactoryBundle(session)
    factories.make_products(2, category="books")
    factories.make_products(1, category="toys")
    categories = ProductRepository(session).categories()
    assert categories == sorted(set(categories))


def test_analytics_repositories_match_data(session: Session) -> None:
    factories = FactoryBundle(session)
    factories.make_products(4, price=100.0)
    factories.make_users(2)
    session.commit()

    analytics = AnalyticsRepository(session)
    counts = analytics.counts()
    assert counts["products"] == 4
    assert counts["users"] == 2
    assert counts["interactions"] == 0

    stats = analytics.price_stats()
    assert stats["min"] == 100.0
    assert stats["max"] == 100.0
    assert stats["average"] == 100.0


def test_user_repository_interactions(session: Session) -> None:
    factories = FactoryBundle(session)
    product = factories.make_product()
    user = factories.make_user()
    factories.make_interaction(user, product)
    session.commit()

    repo = UserRepository(session)
    assert repo.get(user.id) is not None
    assert len(repo.interactions_for(user.id)) == 1
    assert len(repo.all_interactions()) == 1


def test_foreign_key_enforcement_is_active(session: Session) -> None:
    """PRAGMA foreign_keys=ON must be set on every connection."""
    result = session.execute(text("PRAGMA foreign_keys")).scalar()
    assert result == 1
