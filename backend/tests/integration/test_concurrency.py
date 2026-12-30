"""Concurrency tests: the ML registry must stay consistent under parallel use.

Rebuilds are serialised on a lock and published as one immutable snapshot,
so threads reading while others refresh never observe a torn cache. Each
thread uses its own session (SQLAlchemy sessions are not thread-safe).
"""

from __future__ import annotations

import threading

from app import db as db_module
from app.ml.registry import MLRegistry
from tests.factories import FactoryBundle

THREADS = 8
REFRESHES_PER_THREAD = 3


def _worker(registry: MLRegistry, barrier: threading.Barrier, errors: list[BaseException]) -> None:
    session = db_module.get_session_factory()()
    try:
        barrier.wait(timeout=10)
        for _ in range(REFRESHES_PER_THREAD):
            registry.ensure_fresh(session)
            # Accessors must always return a coherent combination: a
            # recommender built from exactly the products we can list.
            products = registry.text_products
            recommender = registry.recommender
            index = registry.visual_index
            assert recommender is not None, "recommender missing from snapshot"
            assert len(products) == 6, f"torn snapshot: {len(products)} products"
            assert index is not None
    except BaseException as exc:
        errors.append(exc)
    finally:
        session.close()


def test_parallel_ensure_fresh_yields_consistent_snapshots(
    app: object, factories: FactoryBundle
) -> None:
    factories.make_products(6)
    factories.make_users(3)
    factories.make_interactions()
    factories.commit()

    registry: MLRegistry = app.state.ml  # type: ignore[attr-defined]
    errors: list[BaseException] = []
    barrier = threading.Barrier(THREADS)
    threads = [
        threading.Thread(target=_worker, args=(registry, barrier, errors)) for _ in range(THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert all(not thread.is_alive() for thread in threads), "workers deadlocked"
    assert errors == [], f"workers failed: {errors}"

    # The final published snapshot still matches the database.
    session = db_module.get_session_factory()()
    try:
        registry.ensure_fresh(session)
    finally:
        session.close()
    assert len(registry.text_products) == 6
    assert registry.recommender is not None


def test_concurrent_predictor_access_loads_one_instance(app: object) -> None:
    """The price artifact is loaded exactly once, even under a race."""
    registry: MLRegistry = app.state.ml  # type: ignore[attr-defined]
    results: list[object] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def load() -> None:
        try:
            instance = registry.predictor
        except BaseException as exc:
            errors.append(exc)
            return
        with lock:
            results.append(instance)

    threads = [threading.Thread(target=load) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == [], f"predictor load failed: {errors}"
    assert len(results) == THREADS
    assert all(instance is results[0] for instance in results), "predictor loaded twice"


def test_mark_dirty_during_reads_is_safe(app: object, factories: FactoryBundle) -> None:
    """mark_dirty (called by write endpoints) must never race a reader."""
    factories.make_products(3)
    factories.commit()

    registry: MLRegistry = app.state.ml  # type: ignore[attr-defined]
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        session = db_module.get_session_factory()()
        try:
            while not stop.is_set():
                registry.ensure_fresh(session)
                _ = len(registry.text_products)
        except BaseException as exc:
            errors.append(exc)
        finally:
            session.close()

    def writer() -> None:
        try:
            for _ in range(50):
                registry.mark_dirty()
        except BaseException as exc:
            errors.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(4)]
    writer_thread = threading.Thread(target=writer)
    for thread in readers:
        thread.start()
    writer_thread.start()
    writer_thread.join(timeout=30)
    stop.set()
    for thread in readers:
        thread.join(timeout=30)

    assert all(not thread.is_alive() for thread in readers), "reader deadlocked"
    assert errors == [], f"concurrent mark_dirty failed: {errors}"
