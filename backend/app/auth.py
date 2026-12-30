"""API-key authentication.

The platform uses a single shared secret delivered in the ``X-API-Key``
header (machine-to-machine style). Behaviour:

* ``SCA_API_KEY`` empty/unset  -> authentication disabled (local dev, tests);
* ``SCA_API_KEY`` set          -> every route mounted with
  :func:`require_api_key` demands a byte-identical key.

Comparison is timing-safe and the API never reveals whether the key was
missing or merely wrong. The health probes stay open so orchestrators can
poll them without credentials.
"""

import secrets
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.errors import UnauthorizedError

#: Header carrying the API key. ``auto_error=False`` so we can return the
#: platform's own error envelope instead of FastAPI's default 403.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    request: Request,
    provided: Annotated[str | None, Depends(api_key_header)] = None,
) -> None:
    """Dependency enforcing the API key when one is configured.

    Raises :class:`UnauthorizedError` (401, ``unauthorized`` envelope) when a
    key is configured but the request carries no key or a different one.
    """
    settings: Settings = request.app.state.settings
    expected = settings.api_key
    if not expected:
        return  # authentication disabled
    if not provided:
        raise UnauthorizedError(
            "Missing X-API-Key header",
            details={"header": "X-API-Key"},
        )
    if not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise UnauthorizedError("Invalid API key")
