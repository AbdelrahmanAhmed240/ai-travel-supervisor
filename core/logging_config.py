"""Structured logging configuration, secret redaction, and correlation ID helpers."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

DEFAULT_LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
_HANDLER_MARKER: str = "_voyage_configured"


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts configured secrets before log emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        api_key = (os.getenv("RAPIDAPI_KEY") or "").strip()
        if not api_key:
            return True

        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)

        if api_key in rendered:
            record.msg = rendered.replace(api_key, "[REDACTED]")
            record.args = ()
        elif isinstance(record.msg, str) and api_key in record.msg:
            record.msg = record.msg.replace(api_key, "[REDACTED]")

        return True


def generate_correlation_id() -> str:
    """Return a short unique correlation ID for tracing a search request."""
    return uuid.uuid4().hex[:12]


def _resolve_log_level(level: int | str | None) -> int:
    """Resolve an integer log level from explicit input or `LOG_LEVEL` env var."""
    if isinstance(level, int):
        return level
    raw = level or os.getenv("LOG_LEVEL", "INFO")
    if isinstance(raw, str):
        resolved = getattr(logging, raw.strip().upper(), None)
        if isinstance(resolved, int):
            return resolved
    return logging.INFO


def configure_logging(level: int | str | None = None) -> logging.Logger:
    """Configure root logging idempotently with timestamps, levels, and redaction.

    Safe to call repeatedly (for example across Streamlit script reruns) without
    attaching duplicate handlers.
    """
    resolved_level = _resolve_log_level(level)
    root_logger = logging.getLogger()

    existing_handler: logging.Handler | None = next(
        (h for h in root_logger.handlers if getattr(h, _HANDLER_MARKER, False)),
        None,
    )

    if existing_handler is None:
        handler: logging.Handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)
        )
        handler.addFilter(SecretRedactingFilter())
        setattr(handler, _HANDLER_MARKER, True)
        root_logger.addHandler(handler)
    else:
        existing_handler.setLevel(resolved_level)

    if root_logger.level == logging.NOTSET or root_logger.level > resolved_level:
        root_logger.setLevel(resolved_level)

    voyage_logger = logging.getLogger("voyage_ai")
    voyage_logger.setLevel(resolved_level)
    return voyage_logger
