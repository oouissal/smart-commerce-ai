"""Shared pytest fixtures.

Every test runs against a private SQLite database inside pytest's ``tmp_path``
so tests are isolated from each other and never touch development or
production data.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import db as db_module  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from tests.factories import FactoryBundle  # noqa: E402


@pytest.fixture()
def database_url(tmp_path: Path) -> str:
    """URL of a brand-new, empty SQLite database for one test."""
    return f"sqlite:///{tmp_path / 'test.db'}"


@pytest.fixture()
def engine(database_url: str) -> Iterator[object]:
    """Isolated database engine with all tables created."""
    db_module.configure(database_url)
    db_module.create_tables()
    yield db_module.get_engine()
    db_module.drop_tables()
    db_module.get_engine().dispose()


@pytest.fixture()
def session(engine: object) -> Iterator[object]:
    """Transactional session bound to the isolated database."""
    db = db_module.get_session_factory()()
    try:
        yield db
        db.rollback()
    finally:
        db.close()


@pytest.fixture(scope="session")
def shared_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-wide directory holding a real, trained price model.

    Training is deterministic, so the model is fitted once per pytest run and
    reused read-only by every test that needs a working predictor. Tests that
    must simulate a missing model point at an empty directory instead.
    """
    from app.ml.price_model import generate_training_frame, save_model, train_model

    artifacts = tmp_path_factory.mktemp("artifacts")
    frame = generate_training_frame(n_samples=800, seed=42)
    pipeline, report = train_model(frame)
    save_model(
        pipeline,
        artifacts / "price_model.joblib",
        {
            **report.to_dict(),
            "note": "trained on demand by the pytest session fixture",
        },
    )
    return artifacts


@pytest.fixture()
def settings(tmp_path: Path, shared_artifacts: Path) -> Settings:
    """Settings with isolated storage and a usable price model."""
    return Settings(
        artifacts_dir=shared_artifacts,
        images_dir=tmp_path / "images",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        # Re-check the DB fingerprint on every request so tests observe data
        # changes immediately (no 1s freshness window between assertions).
        registry_fingerprint_ttl_seconds=0,
        # Phase 2: keep the unit suite on the deterministic, dependency-free
        # backends so it stays fast and offline even when the optional ML
        # extras (torch/faiss) are installed. The CLIP and FAISS paths have
        # dedicated tests plus the benchmark script.
        image_backend="histogram",
        vector_index_backend="numpy",
        _env_file=None,
    )


@pytest.fixture()
def app(engine: object, settings: Settings) -> object:
    """Fresh application instance bound to the isolated database."""
    application = create_app(settings)
    return application


@pytest.fixture()
def client(app: object) -> Iterator[TestClient]:
    """Test client; entering the context runs the startup lifespan."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def factories(session: object) -> FactoryBundle:
    """Reusable test-data factories bound to the current session."""
    return FactoryBundle(session)


@pytest.fixture()
def seeded_client(client: TestClient, factories: FactoryBundle) -> TestClient:
    """Client with a small, deterministic catalogue already loaded."""
    factories.make_products(6)
    factories.make_users(3)
    factories.make_interactions()
    # Commit so the data is visible to the API's own sessions (a separate
    # connection cannot see uncommitted rows) and the write lock is released.
    factories.commit()
    # Data changed outside the API: refresh the ML cache explicitly.
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]
    return client
