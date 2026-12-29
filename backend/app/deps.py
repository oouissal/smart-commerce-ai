"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.db import get_db
from app.ml.registry import MLRegistry

DBSession = Annotated[Session, Depends(get_db)]


def get_registry(request: Request) -> MLRegistry:
    """Return the process-wide ML registry attached to the app state."""
    registry: MLRegistry = request.app.state.ml
    return registry


Registry = Annotated[MLRegistry, Depends(get_registry)]


def fresh_registry(session: DBSession, registry: Registry) -> MLRegistry:
    """Registry guaranteed to reflect the current database contents."""
    registry.ensure_fresh(session)
    return registry


FreshRegistry = Annotated[MLRegistry, Depends(fresh_registry)]
