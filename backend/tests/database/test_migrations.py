"""Migration tests: a fresh database must reach the current schema.

``command.check`` fails when the Alembic revisions drift from the SQLAlchemy
metadata, so this test also guards against model changes that were never
migrated.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _config(database_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


@pytest.fixture()
def migration_db(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'migrated.db'}"


def test_upgrade_head_creates_every_table(migration_db: str) -> None:
    cfg = _config(migration_db)
    command.upgrade(cfg, "head")

    con = sqlite3.connect(migration_db.replace("sqlite:///", ""))
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert {
        "products",
        "users",
        "interactions",
        "pipeline_runs",
        "price_predictions",
        "pricing_simulations",
        "alembic_version",
    } <= tables


def test_revisions_have_no_drift_from_models(migration_db: str) -> None:
    """`alembic check` raises when models changed without a migration."""
    cfg = _config(migration_db)
    command.upgrade(cfg, "head")
    command.check(cfg)  # raises ProgrammingError on drift


def test_downgrade_to_base_removes_schema(migration_db: str) -> None:
    cfg = _config(migration_db)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")

    con = sqlite3.connect(migration_db.replace("sqlite:///", ""))
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    # Alembic keeps an empty version table at base; the data schema is gone.
    versions = con.execute("SELECT version_num FROM alembic_version").fetchall()
    con.close()
    assert "products" not in tables
    assert "pipeline_runs" not in tables
    assert versions == []


def test_migration_chain_is_linear() -> None:
    """Exactly one head, and the history is a single linear chain to base."""
    script = ScriptDirectory.from_config(_config("sqlite://"))
    heads = script.get_heads()
    assert len(heads) == 1

    visited: list[str] = []
    current = script.get_revision(heads[0])
    while current is not None:
        assert current.revision not in visited, "cycle in migration history"
        visited.append(current.revision)
        down = current.down_revision
        parents = [down] if isinstance(down, str) else list(down or [])
        assert len(parents) <= 1, "branched migration history"
        current = script.get_revision(parents[0]) if parents else None

    # The walk from head must have reached every revision (i.e. the chain
    # terminates at the initial revision with no dangling parents).
    all_revisions = list(script.walk_revisions("base", "heads"))
    assert len(visited) == len(all_revisions)
