"""Tests for the structured JSON logging configuration."""

from __future__ import annotations

import json
import logging

from app.logging_config import JsonFormatter, configure_logging


def _record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="smart_commerce.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_formatter_emits_single_json_object() -> None:
    payload = json.loads(JsonFormatter().format(_record()))
    assert payload["message"] == "hello world"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "smart_commerce.test"
    assert payload["timestamp"]


def test_formatter_includes_request_extras() -> None:
    payload = json.loads(
        JsonFormatter().format(
            _record(
                request_id="abc", method="GET", path="/health", status_code=200, duration_ms=1.5
            )
        )
    )
    assert payload["request_id"] == "abc"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 1.5


def test_formatter_serialises_exception_details() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = _record()
        record.exc_info = sys.exc_info()
    payload = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in payload["exception"]


def test_configure_logging_is_idempotent() -> None:
    root = logging.getLogger()
    before = len([h for h in root.handlers if getattr(h, "_sca_json", False)])

    configure_logging("INFO")
    configure_logging("DEBUG")

    after = len([h for h in root.handlers if getattr(h, "_sca_json", False)])
    assert after == max(before, 1), "configure_logging must not stack handlers"


def test_formatter_ignores_unrelated_extras() -> None:
    """Standard records without request fields must still serialise."""
    payload = json.loads(
        JsonFormatter().format(
            logging.LogRecord(
                name="plain",
                level=logging.WARNING,
                pathname=__file__,
                lineno=1,
                msg="no extras",
                args=(),
                exc_info=None,
            )
        )
    )
    assert payload["message"] == "no extras"
    assert "request_id" not in payload
