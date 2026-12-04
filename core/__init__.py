"""Shared core contracts, validation, URL safety, logging, and error utilities.

This package intentionally depends only on the Python standard library so any
frontend, service, tool, agent, or future Travel Supervisor can import it
without pulling in LLM or UI frameworks.
"""

from core.contracts import (
    AgentCapability,
    AgentRegistry,
    AgentRequest,
    AgentResponse,
    TravelAgent,
)
from core.errors import (
    APIErrorCode,
    build_api_error,
    classify_http_status,
    format_user_error_message,
    is_rate_limited_error,
    sanitize_api_error,
)
from core.logging_config import (
    SecretRedactingFilter,
    configure_logging,
    generate_correlation_id,
)
from core.url_utils import extract_booking_url, is_valid_http_url
from core.validators import (
    is_valid_airport_code,
    is_valid_airport_list,
    is_valid_iso_date,
    normalize_currency,
    validate_airports,
    validate_currency,
    validate_date_range,
    validate_future_date,
    validate_month,
)

__all__ = [
    "APIErrorCode",
    "AgentCapability",
    "AgentRegistry",
    "AgentRequest",
    "AgentResponse",
    "SecretRedactingFilter",
    "TravelAgent",
    "build_api_error",
    "classify_http_status",
    "configure_logging",
    "extract_booking_url",
    "format_user_error_message",
    "generate_correlation_id",
    "is_rate_limited_error",
    "is_valid_airport_code",
    "is_valid_airport_list",
    "is_valid_http_url",
    "is_valid_iso_date",
    "normalize_currency",
    "sanitize_api_error",
    "validate_airports",
    "validate_currency",
    "validate_date_range",
    "validate_future_date",
    "validate_month",
]
