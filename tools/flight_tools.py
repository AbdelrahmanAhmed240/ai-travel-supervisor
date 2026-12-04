"""RapidAPI Google Flights Live API integration tools.

Provides five validated flight search functions backed by the
Google Flights Live API on RapidAPI.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

from core.errors import APIErrorCode, build_api_error, classify_http_status
from core.validators import (
    normalize_currency,
    validate_airports,
    validate_date_range,
    validate_future_date,
    validate_month,
)

load_dotenv()

logger = logging.getLogger(__name__)

# --------------------------------------------------
# RAPIDAPI CONFIGURATION
# --------------------------------------------------
RAPIDAPI_HOST: str = "google-flights-live-api.p.rapidapi.com"
BASE_URL: str = f"https://{RAPIDAPI_HOST}"
DEFAULT_TIMEOUT_SECONDS: int = 60

# --------------------------------------------------
# API ENDPOINTS
# --------------------------------------------------
ONEWAY_ENDPOINT = "/api/google_flights/oneway/v1"
ROUNDTRIP_ENDPOINT = "/api/google_flights/roundtrip/v1"
CHEAPEST_DATES_ENDPOINT = "/api/google_flights/cheapest_dates/v1"
ONEWAY_MULTI_AIRPORT_ENDPOINT = "/api/google_flights/oneway_multi_airport/v1"
ROUNDTRIP_MULTI_AIRPORT_ENDPOINT = "/api/google_flights/roundtrip_multi_airport/v1"


# --------------------------------------------------
# BACKWARD-COMPATIBLE VALIDATION ALIASES
# --------------------------------------------------
def _validate_date(value: str, field_name: str) -> str:
    """Validate a non-past date in strict YYYY-MM-DD format."""
    return validate_future_date(value, field_name)


def _validate_month(value: str) -> str:
    """Validate a non-past month string in strict YYYY-MM format."""
    return validate_month(value)


def _validate_airports(
    value: str | list[str],
    field_name: str,
) -> str | list[str]:
    """Validate and normalize one or more 3-letter IATA airport codes."""
    return validate_airports(value, field_name)


def _normalize_filters(filters: dict[str, Any]) -> dict[str, Any]:
    """Normalize optional API filter values without altering unknown keys."""
    normalized = dict(filters)
    if "currency" in normalized:
        normalized["currency"] = normalize_currency(normalized["currency"])
    return normalized


def _get_request_headers() -> dict[str, str]:
    """Build request headers dynamically from the current `RAPIDAPI_KEY` env var."""
    api_key = (os.getenv("RAPIDAPI_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "RAPIDAPI_KEY is missing. Add it to your .env file."
        )

    return {
        "x-rapidapi-key": api_key,
        "x-rapidapi-host": RAPIDAPI_HOST,
        "Content-Type": "application/json",
    }


# --------------------------------------------------
# COMMON API REQUEST FUNCTION
# --------------------------------------------------
def _send_flight_request(
    endpoint: str,
    payload: dict[str, Any],
    *,
    correlation_id: str | None = None,
) -> dict[str, Any] | list[Any]:
    """Send a POST request to the Google Flights Live API with sanitized errors."""
    if not endpoint:
        raise ValueError("API endpoint is not configured.")

    headers = _get_request_headers()
    url = BASE_URL + endpoint
    cid = correlation_id or "-"
    started = time.perf_counter()

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Flight API request succeeded correlation_id=%s endpoint=%s status=%s duration_ms=%.1f",
            cid,
            endpoint,
            getattr(response, "status_code", 200),
            elapsed_ms,
        )
        return response.json()

    except requests.exceptions.Timeout:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.warning(
            "Flight API request timed out correlation_id=%s endpoint=%s duration_ms=%.1f",
            cid,
            endpoint,
            elapsed_ms,
        )
        return build_api_error(
            error_code=APIErrorCode.TIMEOUT,
            message="Flight API request timed out. Please try again.",
        )

    except requests.exceptions.HTTPError as error:
        elapsed_ms = (time.perf_counter() - started) * 1000
        resp = error.response
        status_code = resp.status_code if resp is not None else None
        retry_after = (
            resp.headers.get("Retry-After")
            if resp is not None and getattr(resp, "headers", None)
            else None
        )
        raw_details = (
            resp.text[:300]
            if resp is not None and getattr(resp, "text", None)
            else str(error)
        )
        logger.warning(
            "Flight API HTTP error correlation_id=%s endpoint=%s status=%s duration_ms=%.1f details=%s",
            cid,
            endpoint,
            status_code,
            elapsed_ms,
            raw_details,
        )
        error_code, safe_message = classify_http_status(status_code)
        return build_api_error(
            error_code=error_code,
            message=safe_message,
            status_code=status_code,
            retry_after=retry_after,
        )

    except requests.exceptions.RequestException as error:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.warning(
            "Flight API connection error correlation_id=%s endpoint=%s duration_ms=%.1f error_type=%s",
            cid,
            endpoint,
            elapsed_ms,
            type(error).__name__,
        )
        return build_api_error(
            error_code=APIErrorCode.CONNECTION_ERROR,
            message="Flight API connection failed. Check your network and try again.",
        )

    except ValueError:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.warning(
            "Flight API invalid JSON response correlation_id=%s endpoint=%s duration_ms=%.1f",
            cid,
            endpoint,
            elapsed_ms,
        )
        return build_api_error(
            error_code=APIErrorCode.INVALID_RESPONSE,
            message="Flight search provider returned an invalid response.",
        )


# --------------------------------------------------
# TOOL 1: ONE-WAY FLIGHTS
# --------------------------------------------------
def search_oneway_flights(
    departure_date: str,
    from_airport: str,
    to_airport: str,
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    """Search real one-way flights."""
    correlation_id = filters.pop("correlation_id", None)
    departure_date = validate_future_date(departure_date, "departure_date")
    from_airport = str(validate_airports(from_airport, "from_airport"))
    to_airport = str(validate_airports(to_airport, "to_airport"))

    payload: dict[str, Any] = {
        "departure_date": departure_date,
        "from_airport": from_airport,
        "to_airport": to_airport,
        **_normalize_filters(filters),
    }

    return _send_flight_request(
        ONEWAY_ENDPOINT,
        payload,
        correlation_id=correlation_id,
    )


# --------------------------------------------------
# TOOL 2: ROUND-TRIP FLIGHTS
# --------------------------------------------------
def search_roundtrip_flights(
    departure_date: str,
    return_date: str,
    from_airport: str,
    to_airport: str,
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    """Search real round-trip flights."""
    correlation_id = filters.pop("correlation_id", None)
    departure_date, return_date = validate_date_range(
        departure_date,
        return_date,
        start_field="departure_date",
        end_field="return_date",
        allow_equal=False,
    )
    from_airport = str(validate_airports(from_airport, "from_airport"))
    to_airport = str(validate_airports(to_airport, "to_airport"))

    payload: dict[str, Any] = {
        "departure_date": departure_date,
        "return_date": return_date,
        "from_airport": from_airport,
        "to_airport": to_airport,
        **_normalize_filters(filters),
    }

    return _send_flight_request(
        ROUNDTRIP_ENDPOINT,
        payload,
        correlation_id=correlation_id,
    )


# --------------------------------------------------
# TOOL 3: CHEAPEST DATES
# --------------------------------------------------
def search_cheapest_dates(
    from_airport: str,
    to_airport: str,
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    """Find the cheapest travel dates in a flexible period."""
    correlation_id = filters.pop("correlation_id", None)
    from_airport = str(validate_airports(from_airport, "from_airport"))
    to_airport = str(validate_airports(to_airport, "to_airport"))

    normalized_filters = _normalize_filters(filters)
    month = normalized_filters.get("month")
    date_from = normalized_filters.get("departure_date_from")
    date_to = normalized_filters.get("departure_date_to")

    # Use either a month OR a date range
    if month and (date_from or date_to):
        raise ValueError(
            "Provide either month or a date range, not both."
        )

    if month:
        normalized_filters["month"] = validate_month(month)

    # Both date-range boundaries are required
    if bool(date_from) != bool(date_to):
        raise ValueError(
            "Provide both departure_date_from and departure_date_to."
        )

    if date_from and date_to:
        date_from, date_to = validate_date_range(
            date_from,
            date_to,
            start_field="departure_date_from",
            end_field="departure_date_to",
            allow_equal=True,
        )
        normalized_filters["departure_date_from"] = date_from
        normalized_filters["departure_date_to"] = date_to

    payload: dict[str, Any] = {
        "from_airport": from_airport,
        "to_airport": to_airport,
        **normalized_filters,
    }

    return _send_flight_request(
        CHEAPEST_DATES_ENDPOINT,
        payload,
        correlation_id=correlation_id,
    )


# --------------------------------------------------
# TOOL 4: ONE-WAY MULTI-AIRPORT
# --------------------------------------------------
def search_oneway_multi_airport(
    departure_date: str,
    from_airport: str | list[str],
    to_airport: str | list[str],
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    """Compare one-way flights across multiple airports."""
    correlation_id = filters.pop("correlation_id", None)
    departure_date = validate_future_date(departure_date, "departure_date")
    normalized_from = validate_airports(from_airport, "from_airport")
    normalized_to = validate_airports(to_airport, "to_airport")

    payload: dict[str, Any] = {
        "departure_date": departure_date,
        "from_airport": normalized_from,
        "to_airport": normalized_to,
        **_normalize_filters(filters),
    }

    return _send_flight_request(
        ONEWAY_MULTI_AIRPORT_ENDPOINT,
        payload,
        correlation_id=correlation_id,
    )


# --------------------------------------------------
# TOOL 5: ROUND-TRIP MULTI-AIRPORT
# --------------------------------------------------
def search_roundtrip_multi_airport(
    departure_date: str,
    return_date: str,
    from_airport: str | list[str],
    to_airport: str | list[str],
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    """Compare round-trip flights across multiple airports."""
    correlation_id = filters.pop("correlation_id", None)
    departure_date, return_date = validate_date_range(
        departure_date,
        return_date,
        start_field="departure_date",
        end_field="return_date",
        allow_equal=False,
    )
    normalized_from = validate_airports(from_airport, "from_airport")
    normalized_to = validate_airports(to_airport, "to_airport")

    payload: dict[str, Any] = {
        "departure_date": departure_date,
        "return_date": return_date,
        "from_airport": normalized_from,
        "to_airport": normalized_to,
        **_normalize_filters(filters),
    }

    return _send_flight_request(
        ROUNDTRIP_MULTI_AIRPORT_ENDPOINT,
        payload,
        correlation_id=correlation_id,
    )
