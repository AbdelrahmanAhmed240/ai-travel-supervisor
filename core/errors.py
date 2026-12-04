"""Unified API error taxonomy and user-safe error sanitization."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class APIErrorCode(StrEnum):
    """Canonical machine-readable error codes for external API integrations."""

    RATE_LIMITED = "RATE_LIMITED"
    AUTH_ERROR = "AUTH_ERROR"
    BAD_REQUEST = "BAD_REQUEST"
    NOT_FOUND = "NOT_FOUND"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    TIMEOUT = "TIMEOUT"
    CONNECTION_ERROR = "CONNECTION_ERROR"
    INVALID_RESPONSE = "INVALID_RESPONSE"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


def classify_http_status(status_code: int | None) -> tuple[APIErrorCode, str]:
    """Map an HTTP status code to a canonical error code and safe user message."""
    if status_code == 429:
        return (
            APIErrorCode.RATE_LIMITED,
            "Flight search rate limit or monthly API quota reached. "
            "Please try again later or check your RapidAPI plan.",
        )

    if status_code in (401, 403):
        return (
            APIErrorCode.AUTH_ERROR,
            "Flight API authentication failed. Please verify your RAPIDAPI_KEY "
            "and subscription.",
        )

    if status_code == 400:
        return (
            APIErrorCode.BAD_REQUEST,
            "The flight search request was rejected due to invalid search parameters.",
        )

    if status_code == 404:
        return (
            APIErrorCode.NOT_FOUND,
            "The requested flight search endpoint was not found.",
        )

    if status_code is not None and 500 <= status_code < 600:
        return (
            APIErrorCode.UPSTREAM_ERROR,
            "The flight search provider is temporarily unavailable. Please try again shortly.",
        )

    return (
        APIErrorCode.UPSTREAM_ERROR,
        "The flight search provider returned an unexpected error. Please try again.",
    )


def build_api_error(
    *,
    error_code: APIErrorCode,
    message: str,
    status_code: int | None = None,
    retry_after: str | None = None,
) -> dict[str, Any]:
    """Construct a clean, user-safe API error dictionary without raw vendor bodies."""
    payload: dict[str, Any] = {
        "error": message,
        "error_code": str(error_code),
    }
    if status_code is not None:
        payload["status_code"] = status_code
    if retry_after:
        payload["retry_after"] = retry_after
    return payload


def is_rate_limited_error(result: Any) -> bool:
    """Return True if an API response dict represents an HTTP 429 rate-limit error."""
    if not isinstance(result, dict):
        return False
    return (
        result.get("status_code") == 429
        or result.get("error_code") == str(APIErrorCode.RATE_LIMITED)
    )


def sanitize_api_error(result: dict[str, Any]) -> dict[str, Any]:
    """Return a sanitized copy of an error payload safe to show in the UI.

    Strips raw upstream response text, stack traces, and vendor-internal details.
    """
    status_code = result.get("status_code")
    retry_after = result.get("retry_after")

    if isinstance(status_code, int):
        code, safe_msg = classify_http_status(status_code)
        return build_api_error(
            error_code=code,
            message=safe_msg,
            status_code=status_code,
            retry_after=str(retry_after) if retry_after else None,
        )

    raw_code = result.get("error_code")
    if raw_code in {item.value for item in APIErrorCode}:
        safe_msg = str(
            result.get("error") or "An error occurred while searching for flights."
        )
        return build_api_error(
            error_code=APIErrorCode(raw_code),
            message=safe_msg,
            retry_after=str(retry_after) if retry_after else None,
        )

    fallback_msg = str(
        result.get("error") or "An unexpected error occurred while searching for flights."
    )
    return build_api_error(
        error_code=APIErrorCode.UNKNOWN_ERROR,
        message=fallback_msg,
    )


def format_user_error_message(result: dict[str, Any]) -> str:
    """Format a sanitized error payload into a concise, user-friendly string."""
    safe = sanitize_api_error(result)
    msg = safe["error"]
    retry_after = safe.get("retry_after")
    if retry_after:
        return f"{msg} (Retry after: {retry_after}s)"
    return msg
