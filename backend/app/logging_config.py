"""Structured JSON logging for the backend.

Every ``app.*`` log line is a single JSON object so logs can be shipped to any
log viewer without a custom parser.

Design notes:
* the level is applied to the ``app`` logger namespace only — raising the
  root level to INFO would also enable SQLAlchemy's INFO statement logging
  (its loggers inherit the root level), flooding output with SQL;
* the root handler filters to ``app.*`` so third-party loggers (uvicorn,
  sqlalchemy) keep their own formatting and are not duplicated;
* ``configure_logging`` is idempotent: creating several FastAPI apps in one
  process (tests) never stacks duplicate handlers.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

#: Attributes attached by the request-logging middleware (see app.main).
EXTRA_FIELDS = ("request_id", "method", "path", "status_code", "duration_ms")

#: Only these namespaces are rendered as JSON by the root handler.
JSON_NAMESPACES = ("app",)


class JsonFormatter(logging.Formatter):
    """Render each record as one JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in EXTRA_FIELDS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class AppNamespaceFilter(logging.Filter):
    """Let only application loggers through (keeps uvicorn output untouched)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return any(record.name == ns or record.name.startswith(f"{ns}.") for ns in JSON_NAMESPACES)


def configure_logging(level: str = "INFO") -> None:
    """Enable structured logging for the application namespace (idempotent)."""
    normalized = level.upper()
    logging.getLogger("app").setLevel(normalized)

    root = logging.getLogger()
    for handler in root.handlers:
        if getattr(handler, "_sca_json", False):
            handler.setLevel(normalized)
            return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(AppNamespaceFilter())
    handler.setLevel(normalized)
    handler._sca_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)
