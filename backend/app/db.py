"""Database engine, session factory and FastAPI dependency."""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _enable_sqlite_pragmas(dbapi_connection: object, _connection_record: object) -> None:
    """Enforce foreign keys and WAL mode on every SQLite connection."""
    cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def configure(database_url: str | None = None) -> Engine:
    """Create (or replace) the engine/session factory for ``database_url``.

    Tests call this to point the application at an isolated database.
    """
    global _engine, _session_factory

    url = database_url or get_settings().database_url
    connect_args: dict[str, object] = {}
    if url.startswith("sqlite"):
        # Required so FastAPI's threadpool can use the same connection.
        connect_args["check_same_thread"] = False

    if _engine is not None:
        _engine.dispose()

    _engine = create_engine(url, connect_args=connect_args, future=True)
    if url.startswith("sqlite"):
        event.listen(_engine, "connect", _enable_sqlite_pragmas)
    _session_factory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    """Return the current engine, configuring the default one on first use."""
    if _engine is None:
        configure()
    assert _engine is not None
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the current session factory."""
    if _session_factory is None:
        configure()
    assert _session_factory is not None
    return _session_factory


def create_tables() -> None:
    """Create all tables defined by the ORM models."""
    Base.metadata.create_all(get_engine())


def drop_tables() -> None:
    """Drop all tables defined by the ORM models."""
    Base.metadata.drop_all(get_engine())


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a database session.

    Request-wide transaction policy (the only place that commits):

    * the transaction commits automatically once the handler completed and
      its response serialised successfully;
    * any exception thrown by the handler rolls the transaction back before
      propagating, so a failed request can never leave partial writes.

    Handlers must therefore not call ``session.commit()`` themselves.
    """
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    else:
        session.commit()
    finally:
        session.close()
