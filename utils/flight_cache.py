"""Streamlit TTL caching wrapper for flight searches (never caches errors)."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import streamlit as st

from tools.flight_tools import (
    normalize_currency,
    search_cheapest_dates,
    search_oneway_flights,
    search_roundtrip_flights,
)

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 300
CACHE_MAX_ENTRIES = 256


class _UncacheableAPIError(Exception):
    """Sentinel exception used so error/rate-limit responses skip st.cache_data."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__(str(result.get("error", "API error")))
        self.result = result


@st.cache_data(ttl=CACHE_TTL_SECONDS, max_entries=CACHE_MAX_ENTRIES, show_spinner=False)
def _cached_flight_search(
    trip_type: str,
    from_airport: str,
    to_airport: str,
    departure_date: str | None,
    return_date: str | None,
    month: str | None,
    currency: str,
    adults: int | None = None,
    travel_class: str | None = None,
    _miss_marker: list[bool] | None = None,
    _correlation_id: str | None = None,
) -> dict[str, Any] | list[Any]:
    if _miss_marker is not None:
        _miss_marker.append(True)

    extra: dict[str, Any] = {}
    if _correlation_id:
        extra["correlation_id"] = _correlation_id
    if adults is not None:
        extra["adults"] = adults
    if travel_class is not None:
        extra["travel_class"] = travel_class

    if trip_type == "One-way" and departure_date is not None:
        result = search_oneway_flights(
            departure_date=departure_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
            **extra,
        )
    elif trip_type == "Round-trip" and departure_date is not None and return_date is not None:
        result = search_roundtrip_flights(
            departure_date=departure_date,
            return_date=return_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
            **extra,
        )
    else:
        result = search_cheapest_dates(
            from_airport=from_airport,
            to_airport=to_airport,
            month=month or date.today().strftime("%Y-%m"),
            currency=currency,
            **extra,
        )

    if isinstance(result, dict) and result.get("error"):
        raise _UncacheableAPIError(result)
    return result


def clear_flight_search_cache() -> None:
    """Clear all cached flight search responses."""
    _cached_flight_search.clear()


def execute_flight_search(
    *,
    trip_type: str,
    from_airport: str,
    to_airport: str,
    departure_date: str | None = None,
    return_date: str | None = None,
    month: str | None = None,
    currency: str = "USD",
    adults: int | None = None,
    travel_class: str | None = None,
    correlation_id: str | None = None,
) -> tuple[dict[str, Any] | list[Any], bool]:
    """Run a 5-minute TTL cached flight search and return `(raw_result, from_cache)`."""
    clean_currency = normalize_currency(currency)
    miss_marker: list[bool] = []
    cid = correlation_id or "-"

    try:
        result = _cached_flight_search(
            trip_type=trip_type,
            from_airport=from_airport,
            to_airport=to_airport,
            departure_date=departure_date,
            return_date=return_date,
            month=month,
            currency=clean_currency,
            adults=adults,
            travel_class=travel_class,
            _miss_marker=miss_marker,
            _correlation_id=correlation_id,
        )
    except _UncacheableAPIError as error:
        logger.info(
            "Flight search returned uncacheable API error correlation_id=%s trip_type=%s route=%s->%s",
            cid, trip_type, from_airport, to_airport,
        )
        return error.result, False

    from_cache = len(miss_marker) == 0
    logger.info(
        "Flight search completed correlation_id=%s trip_type=%s route=%s->%s currency=%s cache_hit=%s",
        cid, trip_type, from_airport, to_airport, clean_currency, from_cache,
    )
    return result, from_cache
