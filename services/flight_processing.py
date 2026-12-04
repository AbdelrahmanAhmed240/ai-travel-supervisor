"""Pure flight result deduplication, ranking, and normalization services.

This module has zero LLM, agent-framework, or UI dependencies so it can be
reused directly by the Streamlit frontend, the Flight Agent, or a future
Travel Supervisor without triggering heavy imports.
"""

from __future__ import annotations

from typing import Any

from core.url_utils import extract_booking_url


def _safe_numeric(value: Any, default: float = float("inf")) -> float:
    """Return a numeric value for sorting, falling back to `default`."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _get_flight_price(flight: dict[str, Any]) -> float | None:
    """Extract numeric price from one-way or round-trip flight payloads."""
    for key in ("price_as_number", "total_price_as_number"):
        value = flight.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _get_flight_duration(flight: dict[str, Any]) -> float | None:
    """Extract duration in seconds from one-way or round-trip flight payloads."""
    for key in ("duration_seconds", "total_duration_seconds"):
        value = flight.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _get_flight_stops(flight: dict[str, Any]) -> float | None:
    """Extract stop count from one-way or round-trip flight payloads."""
    for key in ("stops", "total_stops"):
        value = flight.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _flight_dedup_key(flight: dict[str, Any]) -> tuple[Any, ...]:
    """Build a deterministic deduplication key for a flight result."""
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
        flight.get("departure_description")
        or flight.get("departure_flight_departure_description"),
        flight.get("arrival_description")
        or flight.get("departure_flight_arrival_description"),
        flight.get("return_flight_departure_description"),
        flight.get("return_flight_arrival_description"),
    )


def deduplicate_flights(flights: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate flight entries while preserving order."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []
    for flight in flights:
        key = _flight_dedup_key(flight)
        if key not in seen:
            seen.add(key)
            unique.append(flight)
    return unique


def rank_flight_results(result: Any, limit: int | None = 5) -> dict[str, Any]:
    """Rank flight results deterministically after deduplication.

    Supports both one-way (`price_as_number`, `duration_seconds`, `stops`)
    and round-trip (`total_price_as_number`, `total_duration_seconds`,
    `total_stops`) API response schemas.

    - Cheapest: lowest price.
    - Shortest: lowest duration.
    - Overall ranking: price, then duration, then stops.
    """
    if isinstance(result, dict) and result.get("error"):
        return result

    if not isinstance(result, list):
        return {
            "error": "Unexpected flight API response",
            "result": result,
        }

    valid_flights = deduplicate_flights(
        [
            flight
            for flight in result
            if isinstance(flight, dict) and _get_flight_price(flight) is not None
        ]
    )

    if not valid_flights:
        return {
            "error": "No valid flight results with numeric prices.",
            "total_results": len(result),
        }

    cheapest = min(
        valid_flights,
        key=lambda flight: _safe_numeric(_get_flight_price(flight)),
    )

    flights_with_duration = [
        flight
        for flight in valid_flights
        if _get_flight_duration(flight) is not None
    ]

    shortest = (
        min(
            flights_with_duration,
            key=lambda flight: _safe_numeric(_get_flight_duration(flight)),
        )
        if flights_with_duration
        else None
    )

    direct_flights = [
        flight
        for flight in valid_flights
        if _get_flight_stops(flight) == 0
    ]

    ranked_flights = sorted(
        valid_flights,
        key=lambda flight: (
            _safe_numeric(_get_flight_price(flight)),
            _safe_numeric(_get_flight_duration(flight)),
            _safe_numeric(_get_flight_stops(flight)),
        ),
    )

    top_options = ranked_flights if limit is None else ranked_flights[:limit]

    return {
        "total_results": len(valid_flights),
        "ranking_rule": "Price first, then duration, then stops",
        "cheapest_flight": cheapest,
        "shortest_flight": shortest,
        "direct_flights_available": bool(direct_flights),
        "direct_flights_count": len(direct_flights),
        "top_options": top_options,
        "important_instruction": (
            "Use these calculated rankings exactly. "
            "Do not recalculate or invent prices, durations, or stops. "
            "Do not treat individual flight segments as separate flights. "
            "For EVERY flight option you present (cheapest, shortest, and all "
            "other options), you MUST include its exact `buy_link` URL as a "
            "clickable Markdown link, e.g. [View / Book Flight](<exact buy_link>). "
            "Never omit, shorten, or invent a booking link."
        ),
    }


def normalize_cheapest_dates_results(
    raw_result: Any,
    default_currency: str = "USD",
) -> dict[str, Any]:
    """Normalize cheapest-dates API response while preserving exact booking URLs.

    Each date keeps only its own validated booking URL (or None if the API did
    not return one). URLs are never invented, modified, or copied across dates.
    """
    if isinstance(raw_result, dict) and raw_result.get("error"):
        return raw_result

    if not isinstance(raw_result, dict):
        return {
            "error": "Unexpected cheapest-dates API response.",
            "result": raw_result,
        }

    currency = str(raw_result.get("currency") or default_currency)
    raw_dates = raw_result.get("dates")
    if not isinstance(raw_dates, list):
        raw_dates = []

    normalized_dates: list[dict[str, Any]] = []
    urls_by_date_key: dict[tuple[Any, Any], str] = {}

    for item in raw_dates:
        if not isinstance(item, dict):
            continue
        price = item.get("price")
        if not isinstance(price, (int, float)) or isinstance(price, bool):
            continue

        dep_date = item.get("departure_date")
        ret_date = item.get("return_date")
        buy_link = extract_booking_url(item)

        if buy_link and dep_date:
            urls_by_date_key[(dep_date, ret_date)] = buy_link

        normalized_dates.append(
            {
                "departure_date": dep_date,
                "return_date": ret_date,
                "price": price,
                "buy_link": buy_link,
            }
        )

    normalized_dates.sort(key=lambda entry: entry["price"])

    raw_cheapest = raw_result.get("cheapest")
    cheapest_entry: dict[str, Any] | None = None

    if isinstance(raw_cheapest, dict) and raw_cheapest.get("price") is not None:
        c_dep = raw_cheapest.get("departure_date")
        c_ret = raw_cheapest.get("return_date")
        c_link = extract_booking_url(raw_cheapest) or urls_by_date_key.get(
            (c_dep, c_ret)
        )
        cheapest_entry = {
            "departure_date": c_dep,
            "return_date": c_ret,
            "price": raw_cheapest.get("price"),
            "buy_link": c_link,
        }
    elif normalized_dates:
        cheapest_entry = normalized_dates[0]

    return {
        "currency": currency,
        "trip_type": raw_result.get("trip_type"),
        "nights": raw_result.get("nights"),
        "dates_searched": raw_result.get("dates_searched", len(raw_dates)),
        "dates_with_price": len(normalized_dates),
        "cheapest": cheapest_entry,
        "dates": normalized_dates,
    }


__all__ = [
    "deduplicate_flights",
    "extract_booking_url",
    "normalize_cheapest_dates_results",
    "rank_flight_results",
]
