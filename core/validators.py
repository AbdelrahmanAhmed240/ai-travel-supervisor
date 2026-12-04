"""Unified input validation helpers shared across tools, services, and agents."""

from __future__ import annotations

from datetime import date
from typing import Any


def is_valid_iso_date(value: Any, *, allow_past: bool = False) -> bool:
    """Return True if `value` is a strict YYYY-MM-DD date string."""
    if not isinstance(value, str):
        return False

    cleaned = value.strip()
    if not cleaned or cleaned.lower() in ("null", "none", "unknown"):
        return False

    if len(cleaned) != 10:
        return False

    try:
        parsed_date = date.fromisoformat(cleaned)
    except ValueError:
        return False

    if parsed_date.isoformat() != cleaned:
        return False

    if not allow_past and parsed_date < date.today():
        return False

    return True


def validate_future_date(value: str, field_name: str) -> str:
    """Validate a non-past date in strict YYYY-MM-DD format and return it."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required.")

    cleaned = value.strip()

    if len(cleaned) != 10:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.")

    try:
        parsed_date = date.fromisoformat(cleaned)
    except ValueError as error:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.") from error

    if parsed_date.isoformat() != cleaned:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.")

    if parsed_date < date.today():
        raise ValueError(f"{field_name} cannot be in the past.")

    return cleaned


def validate_date_range(
    start_date: str,
    end_date: str,
    *,
    start_field: str = "departure_date",
    end_field: str = "return_date",
    allow_equal: bool = False,
) -> tuple[str, str]:
    """Validate two future YYYY-MM-DD dates and enforce chronological ordering."""
    clean_start = validate_future_date(start_date, start_field)
    clean_end = validate_future_date(end_date, end_field)

    if allow_equal:
        if clean_end < clean_start:
            raise ValueError(f"{end_field} must be after {start_field}.")
    else:
        if clean_end <= clean_start:
            raise ValueError(f"{end_field} must be after {start_field}.")

    return clean_start, clean_end


def validate_month(value: str) -> str:
    """Validate a non-past month string in strict YYYY-MM format and return it."""
    if not isinstance(value, str):
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.")

    cleaned = value.strip()

    if len(cleaned) != 7 or cleaned[4] != "-":
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.")

    try:
        parsed_date = date.fromisoformat(f"{cleaned}-01")
    except ValueError as error:
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.") from error

    if parsed_date.strftime("%Y-%m") != cleaned:
        raise ValueError("month must use YYYY-MM format, e.g. 2027-01.")

    current_month = date.today().replace(day=1)
    if parsed_date < current_month:
        raise ValueError("month cannot be in the past.")

    return cleaned


def is_valid_airport_code(value: Any) -> bool:
    """Return True if `value` is a valid 3-letter alphabetic IATA airport code."""
    return (
        isinstance(value, str)
        and len(value.strip()) == 3
        and value.strip().isalpha()
    )


def is_valid_airport_list(value: Any) -> bool:
    """Return True if `value` is a non-empty list of valid 3-letter IATA codes."""
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(is_valid_airport_code(airport) for airport in value)
    )


def validate_airports(
    value: str | list[str],
    field_name: str,
) -> str | list[str]:
    """Validate and normalize one or more 3-letter IATA airport codes."""
    is_list = isinstance(value, list)
    airports = value if is_list else [value]

    if not airports:
        raise ValueError(f"{field_name} cannot be empty.")

    normalized: list[str] = []
    for code in airports:
        if not isinstance(code, str) or not code.strip():
            raise ValueError(
                f"{field_name} must contain valid 3-letter IATA airport codes."
            )

        cleaned = code.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(
                f"{field_name} contains an invalid IATA airport code: '{code}'."
            )
        normalized.append(cleaned)

    return normalized if is_list else normalized[0]


def normalize_currency(currency: Any) -> str:
    """Validate and normalize a 3-letter ISO currency code (e.g. 'USD').

    Raises ValueError for missing or invalid currency codes instead of
    silently falling back to a default.
    """
    if isinstance(currency, str):
        cleaned = currency.strip().upper()
        if len(cleaned) == 3 and cleaned.isalpha():
            return cleaned

    raise ValueError(
        f"Invalid currency code: '{currency}'. "
        "Provide a 3-letter ISO currency code such as USD, EUR, or EGP."
    )


validate_currency = normalize_currency
