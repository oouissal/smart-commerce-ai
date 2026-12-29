"""Alembic environment: binds migrations to the SQLAlchemy metadata.

The URL comes from application settings (``SCA_DATABASE_URL``) unless the
caller overrides ``sqlalchemy.url`` on the Alembic config (used by tests).
``render_as_batch`` keeps future revisions compatible with SQLite, which has
no ``ALTER COLUMN`` — production uses PostgreSQL.
"""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import engine_from_config, pool

from alembic import context

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import models  # noqa: F401,E402  (imports all tables into the metadata)
from app.config import get_settings  # noqa: E402
from app.db import Base  # noqa: E402

config = context.config
target_metadata = Base.metadata


def _database_url() -> str:
    """Config override (tests/CI) -> SCA_DATABASE_URL -> dev default."""
    url = config.get_main_option("sqlalchemy.url")
    if url:
        return url
    return get_settings().database_url


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a live database connection."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live connection."""
    connection = config.attributes.get("connection")
    if connection is None:
        section = config.get_section(config.config_ini_section, {})
        section["sqlalchemy.url"] = _database_url()
        engine = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
        with engine.connect() as live:
            context.configure(
                connection=live, target_metadata=target_metadata, render_as_batch=True
            )
            with context.begin_transaction():
                context.run_migrations()
        engine.dispose()
    else:
        context.configure(
            connection=connection, target_metadata=target_metadata, render_as_batch=True
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
