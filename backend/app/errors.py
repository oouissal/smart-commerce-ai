"""Domain errors and FastAPI exception handlers.

All error responses share a stable, documented shape::

    {"error": {"code": "not_found", "message": "...", "details": {...}}}
"""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("app.errors")


class AppError(Exception):
    """Base class for expected application errors."""

    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"


class InvalidImageError(ValidationError):
    code = "invalid_image"


class UnsupportedMediaError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"


class UnauthorizedError(AppError):
    status_code = 401
    code = "unauthorized"


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"


def error_envelope(
    code: str, message: str, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build the stable error body shared by every error response."""
    body: dict[str, Any] = {"code": code, "message": message}
    if details:
        body["details"] = details
    return {"error": body}


#: Response entries reused across routers so the OpenAPI document advertises
#: the error contract instead of only showing happy-path schemas.
def error_responses(*codes: int) -> dict[int | str, dict[str, Any]]:
    """Map status codes onto a generic error-envelope description."""
    descriptions = {
        400: "Bad request",
        401: "Missing or invalid API key",
        404: "Not found",
        409: "Conflict",
        413: "Payload too large",
        415: "Unsupported media type",
        422: "Validation error",
        429: "Rate limit exceeded",
        500: "Internal server error",
        503: "Service unavailable",
    }
    return {
        code: {
            "description": descriptions.get(code, "Error"),
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ErrorEnvelope"},
                    "example": {
                        "error": {
                            "code": "error_code",
                            "message": "Human readable message.",
                        }
                    },
                }
            },
        }
        for code in codes
    }


#: JSON Schema for the shared error body, injected into the generated
#: OpenAPI document's ``components.schemas`` so every ``$ref`` emitted by
#: :func:`error_responses` resolves.
ERROR_ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["error"],
    "properties": {
        "error": {
            "type": "object",
            "required": ["code", "message"],
            "properties": {
                "code": {"type": "string", "examples": ["validation_error"]},
                "message": {"type": "string"},
                "details": {"type": "object", "additionalProperties": True},
            },
        }
    },
    "example": {"error": {"code": "not_found", "message": "Product 42 not found"}},
}


def install_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON error handlers to the application."""

    @app.exception_handler(AppError)
    async def _app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = {
            "errors": [
                {
                    "loc": [str(part) for part in err.get("loc", [])],
                    "msg": err.get("msg", ""),
                    "type": err.get("type", ""),
                }
                for err in exc.errors()
            ]
        }
        return JSONResponse(
            status_code=422,
            content=error_envelope("validation_error", "Request validation failed", details),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict):
            return JSONResponse(status_code=exc.status_code, content=detail)
        message = detail if isinstance(detail, str) else "Request failed"
        code = "http_error"
        details: dict[str, Any] | None = None
        if exc.status_code == 404:
            code = "not_found"
        elif exc.status_code == 405:
            code = "method_not_allowed"
        elif exc.status_code == 413:
            # Raised by Starlette's RequestBodyLimitMiddleware for streamed
            # bodies that exceed the cap; mirror the declared-CL precheck by
            # always reporting the configured limit.
            code = "payload_too_large"
            settings = getattr(request.app.state, "settings", None)
            limit = getattr(settings, "max_upload_bytes", None)
            if limit is not None:
                details = {"limit": limit}
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(code, message, details),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        """Last resort: keep the error envelope even for unexpected bugs.

        Without this handler Starlette returns a plain-text 500, breaking the
        documented contract and hiding the correlation id. The traceback is
        logged with the request id so the failure stays diagnosable.

        Most route failures never reach this handler: the request-logging
        middleware (see :mod:`app.main`) converts them to the same envelope
        *inside* the CORS layer, because ServerErrorMiddleware — where this
        handler runs — sits outside every user middleware and would otherwise
        strip CORS headers from 500 responses. This handler remains the
        safety net for failures raised outside that middleware.
        """
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "unhandled exception on %s %s (request_id=%s)",
            request.method,
            request.url.path,
            request_id,
        )
        response = JSONResponse(
            status_code=500,
            content=error_envelope("internal_error", "An unexpected internal error occurred"),
        )
        if request_id:
            response.headers["X-Request-ID"] = request_id
        return response
