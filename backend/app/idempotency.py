"""Idempotency-key support for POSTs that write an audit trail.

Clients may send an ``Idempotency-Key`` header (RFC-style, ≤128 chars):

* first request with a given key executes normally; its response is stored;
* a repeat with the same key *and* payload replays the stored response with
  no new side effects (no duplicated predictions/simulations);
* reusing a key with a different payload returns 409 ``idempotency_conflict``.

Keys are scoped per endpoint, so one key may be used independently against
different routes. Storage lives in the same transaction as the endpoint's
own writes (committed by ``get_db``), keeping the record and the side effect
atomic.
"""

from __future__ import annotations

import hashlib
import json
from typing import TypeVar

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.errors import AppError, ValidationError
from app.models import IdempotencyRecord

MAX_KEY_LENGTH = 128

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class IdempotencyConflictError(AppError):
    """The same key was reused with a different payload."""

    status_code = 409
    code = "idempotency_conflict"


def normalise_key(key: str | None) -> str | None:
    """Validate the incoming header; blank means 'no idempotency'."""
    if key is None:
        return None
    trimmed = key.strip()
    if not trimmed:
        return None
    if len(trimmed) > MAX_KEY_LENGTH:
        raise ValidationError(
            f"Idempotency-Key must be at most {MAX_KEY_LENGTH} characters",
            details={"max_length": MAX_KEY_LENGTH},
        )
    return trimmed


def payload_hash(payload: BaseModel) -> str:
    """Stable hash of the request payload (order-insensitive JSON)."""
    canonical = json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def find(session: Session, key: str, endpoint: str) -> IdempotencyRecord | None:
    """Return the stored record for this key+endpoint, if any."""
    return session.scalar(
        select(IdempotencyRecord).where(
            IdempotencyRecord.key == key,
            IdempotencyRecord.endpoint == endpoint,
        )
    )


def replay_or_none(
    session: Session, key: str | None, endpoint: str, digest: str
) -> IdempotencyRecord | None:
    """Return the record to replay, raising on key/payload conflicts.

    Must be called *before* the endpoint performs any side effect.
    """
    if key is None:
        return None
    stored = find(session, key, endpoint)
    if stored is None:
        return None
    if stored.request_hash != digest:
        raise IdempotencyConflictError(
            "Idempotency-Key was already used with a different payload",
            details={"endpoint": endpoint},
        )
    return stored


def store(
    session: Session,
    *,
    key: str,
    endpoint: str,
    digest: str,
    response: BaseModel,
    status_code: int = 200,
) -> None:
    """Persist the response for later replay.

    Flushes immediately so a concurrent duplicate surfaces as
    :class:`IntegrityError` here rather than at commit time (when it could no
    longer be turned into a replay).
    """
    session.add(
        IdempotencyRecord(
            key=key,
            endpoint=endpoint,
            request_hash=digest,
            response_status=status_code,
            response_body=response.model_dump(mode="json"),
        )
    )
    session.flush()


def store_or_replay(
    session: Session,
    *,
    key: str | None,
    endpoint: str,
    digest: str,
    response: ResponseT,
) -> ResponseT | None:
    """Store ``response``; on a lost race, roll back and replay the winner.

    Returns the response to send, or ``None`` when the caller should send the
    response it just computed.
    """
    if key is None:
        return None
    try:
        store(session, key=key, endpoint=endpoint, digest=digest, response=response)
    except IntegrityError:
        # A concurrent request with the same key committed first (or holds
        # the row): discard our writes and replay theirs instead.
        session.rollback()
        stored = find(session, key, endpoint)
        if stored is None or stored.request_hash != digest:
            raise
        return type(response).model_validate(stored.response_body)
    return None
