"""Google Flights Live API tools: search, validation, fallback, and result ranking."""
from __future__ import annotations

import ipaddress
import logging
import os
import time
from datetime import date
from typing import Any
from urllib.parse import parse_qs, urlparse
import requests
from dotenv import load_dotenv
load_dotenv()
logger = logging.getLogger(__name__)

RAPIDAPI_HOST = "google-flights-live-api.p.rapidapi.com"
BASE_URL = f"https://{RAPIDAPI_HOST}"
DEFAULT_TIMEOUT_SECONDS = 60

ONEWAY_ENDPOINT = "/api/google_flights/oneway/v1"
ROUNDTRIP_ENDPOINT = "/api/google_flights/roundtrip/v1"
CHEAPEST_DATES_ENDPOINT = "/api/google_flights/cheapest_dates/v1"
ONEWAY_MULTI_AIRPORT_ENDPOINT = "/api/google_flights/oneway_multi_airport/v1"
ROUNDTRIP_MULTI_AIRPORT_ENDPOINT = "/api/google_flights/roundtrip_multi_airport/v1"

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def is_valid_iso_date(value: Any, *, allow_past: bool = False) -> bool:
    """Return whether value is a strict YYYY-MM-DD date and is not in the past."""
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if len(cleaned) != 10 or cleaned.lower() in {"null", "none", "unknown"}:
        return False
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError:
        return False
    return parsed.isoformat() == cleaned and (allow_past or parsed >= date.today())

def validate_future_date(value: str, field_name: str) -> str:
    """Validate and return a YYYY-MM-DD date that is today or in the future."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required.")
    cleaned = value.strip()
    if not is_valid_iso_date(cleaned):
        if len(cleaned) == 10:
            try:
                parsed = date.fromisoformat(cleaned)
            except ValueError:
                parsed = None
            if parsed is not None and parsed < date.today():
                raise ValueError(f"{field_name} cannot be in the past.")
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.")
    return cleaned

def validate_date_range(
    start_date: str,
    end_date: str,
    *,
    start_field: str = "departure_date",
    end_field: str = "return_date",
    allow_equal: bool = False,
) -> tuple[str, str]:
    start = validate_future_date(start_date, start_field)
    end = validate_future_date(end_date, end_field)
    if (end < start) if allow_equal else (end <= start):
        raise ValueError(f"{end_field} must be after {start_field}.")
    return start, end

def validate_month(value: str) -> str:
    """Validate a non-past month in YYYY-MM format."""
    if not isinstance(value, str):
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.")
    cleaned = value.strip()
    try:
        parsed = date.fromisoformat(f"{cleaned}-01")
    except ValueError as error:
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.") from error
    if parsed.strftime("%Y-%m") != cleaned:
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.")
    if parsed < date.today().replace(day=1):
        raise ValueError("month cannot be in the past.")
    return cleaned

def is_valid_airport_code(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) == 3 and value.strip().isalpha()

def is_valid_airport_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        is_valid_airport_code(code) for code in value
    )

def validate_airports(value: str | list[str], field_name: str) -> str | list[str]:
    """Normalize one IATA code or a list of IATA codes."""
    is_list = isinstance(value, list)
    airports = value if is_list else [value]
    if not airports:
        raise ValueError(f"{field_name} cannot be empty.")

    normalized = []
    for code in airports:
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"{field_name} must contain valid 3-letter IATA airport codes.")
        cleaned = code.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(f"{field_name} contains an invalid IATA airport code: '{code}'.")
        normalized.append(cleaned)
    return normalized if is_list else normalized[0]

def normalize_currency(currency: Any) -> str:
    if isinstance(currency, str):
        cleaned = currency.strip().upper()
        if len(cleaned) == 3 and cleaned.isalpha():
            return cleaned
    raise ValueError(
        f"Invalid currency code: '{currency}'. "
        "Provide a 3-letter ISO currency code such as USD, EUR, or EGP."
    )

# Keep these aliases for existing imports.
_validate_date = validate_future_date
_validate_month = validate_month
_validate_airports = validate_airports

def _normalize_filters(filters: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(filters)
    if "currency" in normalized:
        normalized["currency"] = normalize_currency(normalized["currency"])
    return normalized

# ---------------------------------------------------------------------------
# API requests and errors
# ---------------------------------------------------------------------------
def _classify_http_status(status_code: int | None) -> tuple[str, str]:
    messages = {
        429: (
            "RATE_LIMITED",
            "Flight search rate limit or monthly API quota reached. "
            "Please try again later or check your RapidAPI plan.",
        ),
        401: ("AUTH_ERROR", "Flight API authentication failed. Please verify your RAPIDAPI_KEY."),
        403: ("AUTH_ERROR", "Flight API authentication failed. Please verify your RAPIDAPI_KEY."),
        400: (
            "BAD_REQUEST",
            "The flight search request was rejected due to invalid search parameters.",
        ),
        404: ("NOT_FOUND", "The requested flight search endpoint was not found."),
    }
    if status_code in messages:
        return messages[status_code]
    if status_code is not None and 500 <= status_code < 600:
        return (
            "UPSTREAM_ERROR",
            "The flight search provider is temporarily unavailable. Please try again shortly.",
        )
    return (
        "UPSTREAM_ERROR",
        "The flight search provider returned an unexpected error. Please try again.",
    )

def _get_request_headers() -> dict[str, str]:
    api_key = (os.getenv("RAPIDAPI_KEY") or "").strip()
    if not api_key:
        raise ValueError("RAPIDAPI_KEY is missing. Add it to your .env file.")
    return {
        "x-rapidapi-key": api_key,
        "x-rapidapi-host": RAPIDAPI_HOST,
        "Content-Type": "application/json",
    }

def _send_primary_flight_request(
    endpoint: str,
    payload: dict[str, Any],
    *,
    correlation_id: str | None = None,
) -> dict[str, Any] | list[Any]:
    """Send one request to RapidAPI and return data or a structured error."""
    if not endpoint:
        raise ValueError("API endpoint is not configured.")

    headers = _get_request_headers()
    cid = correlation_id or "-"
    started = time.perf_counter()
    try:
        response = requests.post(
            BASE_URL + endpoint,
            headers=headers,
            json=payload,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        result = response.json()
        logger.info(
            "Flight API succeeded correlation_id=%s endpoint=%s status=%s duration_ms=%.1f",
            cid, endpoint, response.status_code, (time.perf_counter() - started) * 1000,
        )
        return result

    except requests.exceptions.Timeout:
        logger.warning(
            "Flight API timed out correlation_id=%s endpoint=%s duration_ms=%.1f",
            cid, endpoint, (time.perf_counter() - started) * 1000,
        )
        return {"error": "Flight API request timed out. Please try again.", "error_code": "TIMEOUT"}

    except requests.exceptions.HTTPError as error:
        response = error.response
        status = response.status_code if response is not None else None
        code, message = _classify_http_status(status)
        result = {"error": message, "error_code": code}
        if status is not None:
            result["status_code"] = status
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                result["retry_after"] = retry_after
        logger.warning(
            "Flight API HTTP error correlation_id=%s endpoint=%s status=%s duration_ms=%.1f",
            cid, endpoint, status, (time.perf_counter() - started) * 1000,
        )
        return result

    except requests.exceptions.RequestException as error:
        logger.warning(
            "Flight API connection error correlation_id=%s endpoint=%s duration_ms=%.1f error_type=%s",
            cid, endpoint, (time.perf_counter() - started) * 1000, type(error).__name__,
        )
        return {
            "error": "Flight API connection failed. Check your network and try again.",
            "error_code": "CONNECTION_ERROR",
        }

    except ValueError:
        logger.warning(
            "Flight API invalid JSON correlation_id=%s endpoint=%s duration_ms=%.1f",
            cid, endpoint, (time.perf_counter() - started) * 1000,
        )
        return {
            "error": "Flight search provider returned an invalid response.",
            "error_code": "INVALID_RESPONSE",
        }

def fallback_flight_search(
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any] | list[Any]:
    """Call the optional secondary provider configured by FLIGHT_FALLBACK_URL."""
    fallback_url = (os.getenv("FLIGHT_FALLBACK_URL") or "").strip()
    if not fallback_url:
        return {
            "error": "Flight fallback provider is not configured yet.",
            "error_code": "FALLBACK_NOT_CONFIGURED",
            "fallback_configured": False,
        }

    headers = {"Content-Type": "application/json"}
    fallback_key = (os.getenv("FLIGHT_FALLBACK_KEY") or "").strip()
    if fallback_key:
        headers["X-API-Key"] = fallback_key
    try:
        response = requests.post(
            fallback_url.rstrip("/") + endpoint,
            headers=headers,
            json=payload,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return {
            "error": "Flight fallback provider request failed.",
            "error_code": "FALLBACK_ERROR",
            "fallback_configured": True,
        }
    except ValueError:
        return {
            "error": "Flight fallback provider returned an invalid JSON response.",
            "error_code": "FALLBACK_ERROR",
            "fallback_configured": True,
        }

def _should_try_fallback(result: Any) -> bool:
    if result == [] or (isinstance(result, dict) and not result):
        return True
    if not isinstance(result, dict) or not result.get("error"):
        return False
    return result.get("error_code") in {
        "UPSTREAM_ERROR", "TIMEOUT", "CONNECTION_ERROR",
        "RATE_LIMITED", "INVALID_RESPONSE", "NOT_FOUND",
    }

def _send_flight_request(
    endpoint: str,
    payload: dict[str, Any],
    *,
    correlation_id: str | None = None,
) -> dict[str, Any] | list[Any]:
    primary = _send_primary_flight_request(
        endpoint, payload, correlation_id=correlation_id
    )
    if not _should_try_fallback(primary):
        return primary

    fallback_url = (os.getenv("FLIGHT_FALLBACK_URL") or "").strip()
    if fallback_url:
        fallback = fallback_flight_search(endpoint, payload)
        if not (isinstance(fallback, dict) and fallback.get("error")):
            return fallback
    elif isinstance(primary, dict) and primary.get("error"):
        return {
            **primary,
            "fallback_note": "Flight fallback provider is not configured yet.",
        }
    elif primary == []:
        return {
            "error": "No flights returned by primary provider and fallback is not configured yet.",
            "error_code": "NO_RESULTS_AND_NO_FALLBACK",
        }
    return primary

# ---------------------------------------------------------------------------
# Five public search functions
# ---------------------------------------------------------------------------
def search_oneway_flights(
    departure_date: str,
    from_airport: str,
    to_airport: str,
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    correlation_id = filters.pop("correlation_id", None)
    departure_date = validate_future_date(departure_date, "departure_date")
    from_airport = str(validate_airports(from_airport, "from_airport"))
    to_airport = str(validate_airports(to_airport, "to_airport"))
    payload = {
        "departure_date": departure_date,
        "from_airport": from_airport,
        "to_airport": to_airport,
        **_normalize_filters(filters),
    }
    return _send_flight_request(ONEWAY_ENDPOINT, payload, correlation_id=correlation_id)

def search_roundtrip_flights(
    departure_date: str,
    return_date: str,
    from_airport: str,
    to_airport: str,
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    correlation_id = filters.pop("correlation_id", None)
    departure_date, return_date = validate_date_range(
        departure_date, return_date,
        start_field="departure_date", end_field="return_date",
    )
    from_airport = str(validate_airports(from_airport, "from_airport"))
    to_airport = str(validate_airports(to_airport, "to_airport"))
    payload = {
        "departure_date": departure_date,
        "return_date": return_date,
        "from_airport": from_airport,
        "to_airport": to_airport,
        **_normalize_filters(filters),
    }
    return _send_flight_request(ROUNDTRIP_ENDPOINT, payload, correlation_id=correlation_id)

def search_cheapest_dates(
    from_airport: str,
    to_airport: str,
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    correlation_id = filters.pop("correlation_id", None)
    from_airport = str(validate_airports(from_airport, "from_airport"))
    to_airport = str(validate_airports(to_airport, "to_airport"))
    options = _normalize_filters(filters)

    month = options.get("month")
    date_from = options.get("departure_date_from")
    date_to = options.get("departure_date_to")
    if month and (date_from or date_to):
        raise ValueError("Provide either month or a date range, not both.")
    if month:
        options["month"] = validate_month(month)
    if bool(date_from) != bool(date_to):
        raise ValueError("Provide both departure_date_from and departure_date_to.")
    if date_from and date_to:
        options["departure_date_from"], options["departure_date_to"] = validate_date_range(
            date_from, date_to,
            start_field="departure_date_from",
            end_field="departure_date_to",
            allow_equal=True,
        )

    payload = {"from_airport": from_airport, "to_airport": to_airport, **options}
    return _send_flight_request(
        CHEAPEST_DATES_ENDPOINT, payload, correlation_id=correlation_id
    )

def search_oneway_multi_airport(
    departure_date: str,
    from_airport: str | list[str],
    to_airport: str | list[str],
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    correlation_id = filters.pop("correlation_id", None)
    payload = {
        "departure_date": validate_future_date(departure_date, "departure_date"),
        "from_airport": validate_airports(from_airport, "from_airport"),
        "to_airport": validate_airports(to_airport, "to_airport"),
        **_normalize_filters(filters),
    }
    return _send_flight_request(
        ONEWAY_MULTI_AIRPORT_ENDPOINT, payload, correlation_id=correlation_id
    )

def search_roundtrip_multi_airport(
    departure_date: str,
    return_date: str,
    from_airport: str | list[str],
    to_airport: str | list[str],
    **filters: Any,
) -> dict[str, Any] | list[Any]:
    correlation_id = filters.pop("correlation_id", None)
    departure_date, return_date = validate_date_range(
        departure_date, return_date,
        start_field="departure_date", end_field="return_date",
    )
    payload = {
        "departure_date": departure_date,
        "return_date": return_date,
        "from_airport": validate_airports(from_airport, "from_airport"),
        "to_airport": validate_airports(to_airport, "to_airport"),
        **_normalize_filters(filters),
    }
    return _send_flight_request(
        ROUNDTRIP_MULTI_AIRPORT_ENDPOINT, payload, correlation_id=correlation_id
    )

# ---------------------------------------------------------------------------
# Booking URL extraction and flight result processing
# ---------------------------------------------------------------------------
_BOOKING_URL_KEYS = (
    "buy_link", "booking_url", "booking_link", "deep_link",
    "share_url", "url", "link",
)
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain"}

def is_valid_http_url(url: Any) -> bool:
    """Allow public HTTP(S) URLs; reject malformed, local, and private targets."""
    if not isinstance(url, str):
        return False
    candidate = url.strip()
    if not candidate or any(char.isspace() for char in candidate):
        return False
    try:
        parsed = urlparse(candidate)
        hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if not hostname or hostname in _BLOCKED_HOSTNAMES or ".." in hostname:
        return False

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return "." in hostname and all(hostname.split("."))
    return not (
        address.is_private or address.is_loopback or address.is_link_local
        or address.is_multicast or address.is_reserved or address.is_unspecified
    )

def _collect_url_candidates(record: Any, *, depth: int = 0) -> list[str]:
    if depth > 4:
        return []
    found = []
    if isinstance(record, dict):
        found.extend(
            value.strip()
            for key in _BOOKING_URL_KEYS
            if isinstance((value := record.get(key)), str) and value.strip()
        )
        for value in record.values():
            if isinstance(value, (dict, list)):
                found.extend(_collect_url_candidates(value, depth=depth + 1))
    elif isinstance(record, list):
        for item in record:
            if isinstance(item, (dict, list)):
                found.extend(_collect_url_candidates(item, depth=depth + 1))
    return found

def extract_booking_url(record: Any) -> str | None:
    """Return the first safe HTTPS URL, otherwise the first safe HTTP URL."""
    http_urls = []
    for candidate in _collect_url_candidates(record):
        if is_valid_http_url(candidate):
            if candidate.lower().startswith("https://"):
                return candidate
            http_urls.append(candidate)
    return http_urls[0] if http_urls else None

def extract_currency_from_flight(
    flight: dict[str, Any], default_currency: str = ""
) -> str:
    buy_link = flight.get("buy_link")
    if isinstance(buy_link, str) and "curr=" in buy_link:
        try:
            values = parse_qs(urlparse(buy_link).query).get("curr")
            if values and len(values[0]) == 3 and values[0].isalpha():
                return values[0].upper()
        except ValueError:
            pass
    explicit = flight.get("currency")
    if isinstance(explicit, str) and len(explicit.strip()) == 3 and explicit.strip().isalpha():
        return explicit.strip().upper()
    return default_currency.upper() if default_currency else ""

def _as_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None

def _first_number(flight: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        num = _as_number(flight.get(key))
        if num is not None:
            return num
    return None

def _get_flight_price(flight: dict[str, Any]) -> float | None:
    return _first_number(flight, "price_as_number", "total_price_as_number")

def _get_flight_duration(flight: dict[str, Any]) -> float | None:
    return _first_number(flight, "duration_seconds", "total_duration_seconds")

def _get_flight_stops(flight: dict[str, Any]) -> float | None:
    return _first_number(flight, "stops", "total_stops")

def _safe_numeric(value: Any, default: float = float("inf")) -> float:
    num = _as_number(value)
    return num if num is not None else default

def _flight_dedup_key(flight: dict[str, Any]) -> tuple[Any, ...]:
    buy_link = flight.get("buy_link")
    if isinstance(buy_link, str) and buy_link.strip():
        return ("buy_link", buy_link.strip())
    return (
        "fields",
        flight.get("airline") or flight.get("departure_flight_airline"),
        flight.get("return_flight_airline"),
        flight.get("from_airport"),
        flight.get("to_airport"),
        _get_flight_price(flight),
        _get_flight_duration(flight),
        _get_flight_stops(flight),
        flight.get("departure_description") or flight.get("departure_flight_departure_description"),
        flight.get("arrival_description") or flight.get("departure_flight_arrival_description"),
        flight.get("return_flight_departure_description"),
        flight.get("return_flight_arrival_description"),
    )

def deduplicate_flights(flights: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    unique = []
    for flight in flights:
        key = _flight_dedup_key(flight)
        if key not in seen:
            seen.add(key)
            unique.append(flight)
    return unique

def filter_flights(
    flights: list[dict[str, Any]],
    *,
    direct_only: bool = False,
    max_price: float | None = None,
) -> list[dict[str, Any]]:
    filtered = []
    for flight in flights:
        if direct_only and _get_flight_stops(flight) != 0:
            continue
        if max_price is not None and max_price > 0:
            price = _get_flight_price(flight)
            if price is None or price > max_price:
                continue
        filtered.append(flight)
    return filtered

def rank_flight_results(
    result: Any,
    limit: int | None = 5,
    *,
    direct_only: bool = False,
    max_price: float | None = None,
) -> dict[str, Any]:
    """Deduplicate, filter, and rank flights by price, duration, then stops."""
    if isinstance(result, dict) and result.get("error"):
        return result
    if not isinstance(result, list):
        return {"error": "Unexpected flight API response", "result": result}

    flights = deduplicate_flights([
        flight for flight in result
        if isinstance(flight, dict) and _get_flight_price(flight) is not None
    ])
    if not flights:
        return {
            "error": "No valid flight results with numeric prices.",
            "total_results": len(result),
        }

    flights = filter_flights(flights, direct_only=direct_only, max_price=max_price)
    if not flights:
        return {
            "error": "No flights matched your filters (direct-only / maximum price).",
            "total_results": 0,
        }

    cheapest = min(flights, key=lambda flight: _get_flight_price(flight))
    with_duration = [flight for flight in flights if _get_flight_duration(flight) is not None]
    shortest = min(with_duration, key=lambda flight: _get_flight_duration(flight)) if with_duration else None
    direct = [flight for flight in flights if _get_flight_stops(flight) == 0]
    ranked = sorted(
        flights,
        key=lambda flight: (
            _safe_numeric(_get_flight_price(flight)),
            _safe_numeric(_get_flight_duration(flight)),
            _safe_numeric(_get_flight_stops(flight)),
        ),
    )
    return {
        "total_results": len(flights),
        "ranking_rule": "Price first, then duration, then stops",
        "cheapest_flight": cheapest,
        "shortest_flight": shortest,
        "direct_flights_available": bool(direct),
        "direct_flights_count": len(direct),
        "top_options": ranked if limit is None else ranked[:limit],
        "important_instruction": (
            "Use these calculated rankings exactly. Do not recalculate or invent prices, "
            "durations, stops, or currencies. For every flight option presented, include "
            "its exact `buy_link` URL as a Markdown link when available."
        ),
    }

def normalize_cheapest_dates_results(
    raw_result: Any,
    default_currency: str = "USD",
) -> dict[str, Any]:
    """Normalize cheapest-date data and retain each date's exact booking URL."""
    if isinstance(raw_result, dict) and raw_result.get("error"):
        return raw_result
    if not isinstance(raw_result, dict):
        return {"error": "Unexpected cheapest-dates API response.", "result": raw_result}

    currency = str(raw_result.get("currency") or default_currency)
    raw_dates = raw_result.get("dates")
    if not isinstance(raw_dates, list):
        raw_dates = []

    dates = []
    urls_by_date = {}
    for item in raw_dates:
        if not isinstance(item, dict):
            continue
        price = item.get("price")
        if not isinstance(price, (int, float)) or isinstance(price, bool):
            continue
        departure = item.get("departure_date")
        returning = item.get("return_date")
        link = extract_booking_url(item)
        if link and departure:
            urls_by_date[(departure, returning)] = link
        dates.append({
            "departure_date": departure,
            "return_date": returning,
            "price": price,
            "currency": currency,
            "buy_link": link,
        })
    dates.sort(key=lambda item: item["price"])

    raw_cheapest = raw_result.get("cheapest")
    cheapest = None
    if isinstance(raw_cheapest, dict) and raw_cheapest.get("price") is not None:
        departure = raw_cheapest.get("departure_date")
        returning = raw_cheapest.get("return_date")
        cheapest = {
            "departure_date": departure,
            "return_date": returning,
            "price": raw_cheapest.get("price"),
            "currency": currency,
            "buy_link": extract_booking_url(raw_cheapest)
            or urls_by_date.get((departure, returning)),
        }
    elif dates:
        cheapest = dates[0]

    return {
        "currency": currency,
        "trip_type": raw_result.get("trip_type"),
        "nights": raw_result.get("nights"),
        "dates_searched": raw_result.get("dates_searched", len(raw_dates)),
        "dates_with_price": len(dates),
        "cheapest": cheapest,
        "dates": dates,
    }