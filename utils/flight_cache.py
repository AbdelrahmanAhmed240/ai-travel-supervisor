"""Streamlit TTL caching wrapper for RapidAPI flight searches.

Caches successful flight search responses for 5 minutes (300s) with a bounded
cache size (`max_entries=256`) while ensuring error/rate-limit (HTTP 429)
responses are never cached.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import streamlit as st

from core.validators import normalize_currency
from tools.flight_tools import (
    search_cheapest_dates,
    search_oneway_flights,
    search_roundtrip_flights,
)

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS: int = 300
CACHE_MAX_ENTRIES: int = 256


class _UncacheableAPIError(Exception):
    """Internal sentinel raised so API error/429 responses bypass st.cache_data."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__(str(result.get("error", "API error")))
        self.result = result


@st.cache_data(
    ttl=CACHE_TTL_SECONDS,
    max_entries=CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _cached_flight_search(
    trip_type: str,
    from_airport: str,
    to_airport: str,
    departure_date: str | None,
    return_date: str | None,
    month: str | None,
    currency: str,
    _miss_marker: list[bool] | None = None,
    _correlation_id: str | None = None,
) -> dict[str, Any] | list[Any]:
    """Execute a live RapidAPI flight search and cache successful responses only."""
    if _miss_marker is not None:
        _miss_marker.append(True)

    extra = {"correlation_id": _correlation_id} if _correlation_id else {}

    if trip_type == "One-way" and departure_date is not None:
        result = search_oneway_flights(
            departure_date=departure_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
            **extra,
        )
    elif (
        trip_type == "Round-trip"
        and departure_date is not None
        and return_date is not None
    ):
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
    correlation_id: str | None = None,
) -> tuple[dict[str, Any] | list[Any], bool]:
    """Run a TTL-cached flight search and return `(raw_result, from_cache)`."""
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
            _miss_marker=miss_marker,
            _correlation_id=correlation_id,
        )
    except _UncacheableAPIError as error:
        logger.info(
            "Flight search returned uncacheable API error correlation_id=%s trip_type=%s route=%s->%s",
            cid,
            trip_type,
            from_airport,
            to_airport,
        )
        return error.result, False

    from_cache = len(miss_marker) == 0
    logger.info(
        "Flight search completed correlation_id=%s trip_type=%s route=%s->%s currency=%s cache_hit=%s",
        cid,
        trip_type,
        from_airport,
        to_airport,
        clean_currency,
        from_cache,
    )
    return result, from_cache
