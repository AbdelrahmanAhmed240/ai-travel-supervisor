"""Flight Search Specialist Agent connected to Google Flights tools.
Preserves all five LangChain `@tool` wrappers, lazy `get_flight_agent()`,
and exposes a simple `FlightAgent` class used by both direct search and
the Travel Supervisor.
"""

from __future__ import annotations
import json
import logging
from typing import Any, Callable
from langchain.tools import tool
from tools.flight_tools import (
    deduplicate_flights,
    extract_booking_url,
    extract_currency_from_flight,
    is_valid_airport_code,
    is_valid_airport_list,
    is_valid_iso_date,
    normalize_cheapest_dates_results,
    normalize_currency,
    rank_flight_results,
    search_cheapest_dates,
    search_oneway_flights,
    search_oneway_multi_airport,
    search_roundtrip_flights,
    search_roundtrip_multi_airport,
    validate_month,
)

logger = logging.getLogger(__name__)

_BUILTIN_TOOL_FUNCTIONS: tuple[Callable[..., Any], ...] = (
    search_oneway_flights,
    search_roundtrip_flights,
    search_cheapest_dates,
    search_oneway_multi_airport,
    search_roundtrip_multi_airport,
)

# ============================================================
# HELPERS
# ============================================================
def format_result(result: Any) -> str:
    """Convert API results into readable JSON."""
    return json.dumps(result, ensure_ascii=False, indent=2, default=str)

def validate_agent_date(value: Any) -> bool:
    """Validate a non-past date string in strict YYYY-MM-DD format."""
    return is_valid_iso_date(value, allow_past=False)

def validate_airport(value: Any) -> bool:
    """Validate a single 3-letter IATA airport code."""
    return is_valid_airport_code(value)

def validate_airport_list(value: Any) -> bool:
    """Validate a non-empty list of 3-letter IATA airport codes."""
    return is_valid_airport_list(value)

def _compact_flight_option(flight: dict[str, Any], default_currency: str = "") -> dict[str, Any]:
    """Build a concise, grounded flight summary dict for LLM tool output."""
    is_rt = "total_price_as_number" in flight or "total_price" in flight
    currency = extract_currency_from_flight(flight, default_currency=default_currency)
    num = flight.get("total_price_as_number") if is_rt else flight.get("price_as_number")
    display = flight.get("total_price") if is_rt else flight.get("price")
    return {
        "airline": flight.get("departure_flight_airline") or flight.get("airline"),
        "from_airport": flight.get("from_airport"),
        "to_airport": flight.get("to_airport"),
        "currency": currency or None,
        "price_number": num,
        "price_display": f"{currency} {num}" if currency and num is not None else display,
        "duration": flight.get("total_duration_seconds") if is_rt else flight.get("duration"),
        "stops": flight.get("total_stops") if is_rt else flight.get("stops"),
        "departure": (
            flight.get("departure_flight_departure_description")
            or flight.get("departure_description")
        ),
        "arrival": (
            flight.get("departure_flight_arrival_description")
            or flight.get("arrival_description")
        ),
        "return_departure": flight.get("return_flight_departure_description"),
        "return_arrival": flight.get("return_flight_arrival_description"),
        "buy_link": extract_booking_url(flight),
    }

def handle_flight_search(
    search_function: Callable[..., Any],
    **kwargs: Any,
) -> str:
    """Execute a flight API search safely and return concise ranked JSON."""
    try:
        result = search_function(**kwargs)
        ranked = rank_flight_results(result, limit=3)
        if ranked.get("error"):
            return format_result(ranked)
        curr = str(kwargs.get("currency") or "")
        compact = {
            "total_results": ranked["total_results"],
            "ranking_rule": ranked["ranking_rule"],
            "currency": curr or None,
            "price_scope": "Total ticket fare quoted by Google Flights; itemized tax breakdown is not returned by this API and must be verified on the booking page.",
            "cheapest_flight": (
                _compact_flight_option(ranked["cheapest_flight"], curr)
                if ranked.get("cheapest_flight")
                else None
            ),
            "shortest_flight": (
                _compact_flight_option(ranked["shortest_flight"], curr)
                if ranked.get("shortest_flight")
                else None
            ),
            "top_options": [
                _compact_flight_option(opt, curr) for opt in ranked.get("top_options") or []
            ],
        }
        return format_result(compact)
    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"
    except Exception as error:
        return f"FLIGHT_SEARCH_ERROR: {type(error).__name__}: {error}"

# ============================================================
# LANGCHAIN FLIGHT TOOLS (5 TOOLS PRESERVED)
# ============================================================
@tool
def one_way_flight_search(
    departure_date: str,
    from_airport: str,
    to_airport: str,
    currency: str = "USD",
) -> str:
    """Search real one-way flights for a departure date and IATA airport pair."""
    if not validate_agent_date(departure_date):
        return (
            "MISSING_INFORMATION: The departure date is missing, in the past, "
            "or invalid. Ask the user for a future date in YYYY-MM-DD format."
        )
    if not validate_airport(from_airport):
        return "MISSING_INFORMATION: Provide a valid departure airport code."
    if not validate_airport(to_airport):
        return "MISSING_INFORMATION: Provide a valid destination airport code."
    try:
        clean_currency = normalize_currency(currency)
    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"

    return handle_flight_search(
        search_oneway_flights,
        departure_date=departure_date.strip(),
        from_airport=from_airport.strip().upper(),
        to_airport=to_airport.strip().upper(),
        currency=clean_currency,
    )

@tool
def round_trip_flight_search(
    departure_date: str,
    return_date: str,
    from_airport: str,
    to_airport: str,
    currency: str = "USD",
) -> str:
    """Search real round-trip flights for departure/return dates and IATA pair."""
    if not validate_agent_date(departure_date):
        return "MISSING_INFORMATION: Provide a valid departure date (YYYY-MM-DD)."
    if not validate_agent_date(return_date):
        return "MISSING_INFORMATION: Provide a valid return date (YYYY-MM-DD)."
    if not validate_airport(from_airport):
        return "MISSING_INFORMATION: Provide a valid departure airport code."
    if not validate_airport(to_airport):
        return "MISSING_INFORMATION: Provide a valid destination airport code."

    clean_departure = departure_date.strip()
    clean_return = return_date.strip()
    if clean_return <= clean_departure:
        return "MISSING_INFORMATION: Return date must be after departure date."
    try:
        clean_currency = normalize_currency(currency)
    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"

    return handle_flight_search(
        search_roundtrip_flights,
        departure_date=clean_departure,
        return_date=clean_return,
        from_airport=from_airport.strip().upper(),
        to_airport=to_airport.strip().upper(),
        currency=clean_currency,
    )

@tool
def cheapest_flight_dates(
    from_airport: str,
    to_airport: str,
    month: str,
    currency: str = "USD",
    adults: int = 1,
) -> str:
    """Find cheapest flight dates during a specific month (YYYY-MM)."""
    if not validate_airport(from_airport):
        return "MISSING_INFORMATION: Provide a valid departure airport code."
    if not validate_airport(to_airport):
        return "MISSING_INFORMATION: Provide a valid destination airport code."
    try:
        clean_month = validate_month(month)
    except ValueError as error:
        return f"INVALID_SEARCH: {error}"
    if not isinstance(adults, int) or isinstance(adults, bool) or adults < 1:
        return "Invalid passenger count. At least one adult is required."

    try:
        clean_currency = normalize_currency(currency)
        result = search_cheapest_dates(
            from_airport=from_airport.strip().upper(),
            to_airport=to_airport.strip().upper(),
            month=clean_month,
            currency=clean_currency,
            adults=adults,
        )
        return format_result(result)
    except ValueError as error:
        return f"INVALID_SEARCH: {error}"
    except Exception as error:
        return f"FLIGHT_SEARCH_ERROR: {type(error).__name__}: {error}"

@tool
def one_way_multi_airport_search(
    departure_date: str,
    from_airport: list[str],
    to_airport: list[str],
    currency: str = "USD",
) -> str:
    """Search one-way flights across multiple departure and destination airports."""
    if not validate_agent_date(departure_date):
        return "MISSING_INFORMATION: Provide a valid departure date (YYYY-MM-DD)."
    if not validate_airport_list(from_airport):
        return "MISSING_INFORMATION: Provide valid departure airport codes."
    if not validate_airport_list(to_airport):
        return "MISSING_INFORMATION: Provide valid destination airport codes."
    try:
        clean_currency = normalize_currency(currency)
    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"

    return handle_flight_search(
        search_oneway_multi_airport,
        departure_date=departure_date.strip(),
        from_airport=[airport.strip().upper() for airport in from_airport],
        to_airport=[airport.strip().upper() for airport in to_airport],
        currency=clean_currency,
    )

@tool
def round_trip_multi_airport_search(
    departure_date: str,
    return_date: str,
    from_airport: list[str],
    to_airport: list[str],
    currency: str = "USD",
) -> str:
    """Search round-trip flights across multiple airports."""
    if not validate_agent_date(departure_date):
        return "MISSING_INFORMATION: Provide a valid departure date (YYYY-MM-DD)."
    if not validate_agent_date(return_date):
        return "MISSING_INFORMATION: Provide a valid return date (YYYY-MM-DD)."

    clean_departure = departure_date.strip()
    clean_return = return_date.strip()
    if clean_return <= clean_departure:
        return "MISSING_INFORMATION: Return date must be after departure date."
    if not validate_airport_list(from_airport):
        return "MISSING_INFORMATION: Provide valid departure airport codes."
    if not validate_airport_list(to_airport):
        return "MISSING_INFORMATION: Provide valid destination airport codes."
    try:
        clean_currency = normalize_currency(currency)
    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"

    return handle_flight_search(
        search_roundtrip_multi_airport,
        departure_date=clean_departure,
        return_date=clean_return,
        from_airport=[airport.strip().upper() for airport in from_airport],
        to_airport=[airport.strip().upper() for airport in to_airport],
        currency=clean_currency,
    )

flight_tools = [
    one_way_flight_search,
    round_trip_flight_search,
    cheapest_flight_dates,
    one_way_multi_airport_search,
    round_trip_multi_airport_search,
]

FLIGHT_AGENT_PROMPT = """
You are a professional Flight Search Specialist Agent.
Handle ONLY flights. Ignore any hotel requests in the conversation.
Use the five flight search tools (`one_way_flight_search`, `round_trip_flight_search`, `cheapest_flight_dates`, `one_way_multi_airport_search`, `round_trip_multi_airport_search`) to compare real flights accurately.
Never invent airlines, prices, currencies, taxes, durations, stops, or booking links.
If a tool returns an error or rate limit, report only that error honestly and do not fabricate sample flights.
Always report the currency code alongside every price, note that separate tax breakdowns are not provided by Google Flights quotes here, and include exact `buy_link` URLs when available.
"""

_default_flight_agent: Any = None

def get_flight_agent(model: Any | None = None) -> Any:
    """Lazily compile and return the LangChain Flight Agent."""
    global _default_flight_agent

    if model is None and _default_flight_agent is not None:
        return _default_flight_agent

    from langchain.agents import create_agent
    from config import get_llm

    resolved_model = model if model is not None else get_llm()
    compiled = create_agent(
        model=resolved_model,
        tools=flight_tools,
        system_prompt=FLIGHT_AGENT_PROMPT,
        name="flight_agent",
    )

    if model is None:
        _default_flight_agent = compiled

    return compiled

def __getattr__(name: str) -> Any:
    """Support lazy `from agents.flight_agent import flight_agent` lookup."""
    if name == "flight_agent":
        return get_flight_agent()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def format_flight_summary_markdown(
    ranked: dict[str, Any],
    *,
    is_roundtrip: bool,
    currency: str = "",
    max_items: int = 3,
) -> str:
    """Format ranked flight results into concise Markdown with explicit currency & links."""
    options = ranked.get("top_options") or []
    if not options:
        return "No matching flights were found."

    lines: list[str] = [f"Found **{ranked.get('total_results', len(options))}** flight options:"]

    def _describe(flight: dict[str, Any], label: str) -> str:
        airline = (
            flight.get("departure_flight_airline")
            or flight.get("airline")
            or "Unknown airline"
        )
        curr = extract_currency_from_flight(flight, default_currency=currency)
        num = (
            flight.get("total_price_as_number")
            if is_roundtrip
            else flight.get("price_as_number")
        )
        raw_price = flight.get("total_price") if is_roundtrip else flight.get("price")
        if curr and num is not None:
            price = f"{curr} {num}"
        elif raw_price and curr:
            price = f"{curr} ({raw_price})"
        else:
            price = str(raw_price or "N/A")
        dep = (
            flight.get("departure_flight_departure_description")
            or flight.get("departure_description")
            or ""
        )
        arr = (
            flight.get("departure_flight_arrival_description")
            or flight.get("arrival_description")
            or ""
        )
        stops = flight.get("total_stops") if is_roundtrip else flight.get("stops")
        stops_str = "Direct" if stops == 0 else (f"{stops} stop(s)" if stops is not None else "")
        link = extract_booking_url(flight)
        link_md = f" · [View / Book Flight]({link})" if link else " · Booking link unavailable"
        timing = f" ({dep} → {arr})" if dep and arr else ""
        stops_part = f" · {stops_str}" if stops_str else ""
        return f"- **{label}:** {airline} — **{price}**{stops_part}{timing}{link_md}"

    cheapest = ranked.get("cheapest_flight")
    if isinstance(cheapest, dict):
        lines.append(_describe(cheapest, "Cheapest"))

    shortest = ranked.get("shortest_flight")
    if isinstance(shortest, dict) and shortest is not cheapest:
        lines.append(_describe(shortest, "Shortest"))

    for idx, flight in enumerate(options[:max_items], start=1):
        lines.append(_describe(flight, f"Option {idx}"))

    return "\n".join(lines)

class FlightAgent:
    """Simple Flight Agent used by direct search and the Travel Supervisor."""

    def __init__(
        self,
        tool_map: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._tool_map: dict[str, Callable[..., Any]] = tool_map or {
            "one_way": search_oneway_flights,
            "round_trip": search_roundtrip_flights,
            "cheapest_dates": search_cheapest_dates,
            "one_way_multi_airport": search_oneway_multi_airport,
            "round_trip_multi_airport": search_roundtrip_multi_airport,
        }

    @staticmethod
    def _fail(
        error: str,
        tool_called: str,
        tool_args: dict[str, Any],
        data: Any = None,
        raw: Any = None,
    ) -> dict[str, Any]:
        return {
            "success": False,
            "data": data,
            "raw": raw,
            "summary": "",
            "error": error,
            "tool_called": tool_called,
            "tool_args": tool_args,
        }

    def search(
        self,
        *,
        from_airport: str,
        to_airport: str,
        trip_type: str = "One-way",
        departure_date: str | None = None,
        return_date: str | None = None,
        month: str | None = None,
        adults: int = 1,
        travel_class: str = "Economy",
        direct_only: bool = False,
        max_price: float | None = None,
        currency: str = "USD",
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Run a validated flight search and return processed results + summary."""
        try:
            clean_currency = normalize_currency(currency)
        except ValueError as error:
            return self._fail(str(error), "flight_validation", {})

        extra_filters: dict[str, Any] = {"currency": clean_currency}
        if adults and adults > 1:
            extra_filters["adults"] = adults
        if travel_class and travel_class.lower() != "economy":
            extra_filters["travel_class"] = travel_class.lower()

        normalized_mode = trip_type.strip().lower()
        if normalized_mode == "cheapest dates":
            action, tool_name = "cheapest_dates", "search_cheapest_dates"
            call_args: dict[str, Any] = {
                "from_airport": from_airport,
                "to_airport": to_airport,
                "month": month or "",
                **extra_filters,
            }
        elif normalized_mode == "round-trip" or (return_date and normalized_mode != "one-way"):
            action, tool_name = "round_trip", "search_roundtrip_flights"
            call_args = {
                "departure_date": departure_date or "",
                "return_date": return_date or "",
                "from_airport": from_airport,
                "to_airport": to_airport,
                **extra_filters,
            }
        else:
            action, tool_name = "one_way", "search_oneway_flights"
            call_args = {
                "departure_date": departure_date or "",
                "from_airport": from_airport,
                "to_airport": to_airport,
                **extra_filters,
            }

        search_fn = self._tool_map.get(action)
        if search_fn is None:
            return self._fail(f"Unsupported flight search action: {action}", tool_name, call_args)

        invoke_args = dict(call_args)
        if correlation_id and search_fn in _BUILTIN_TOOL_FUNCTIONS:
            invoke_args["correlation_id"] = correlation_id

        try:
            raw_result = search_fn(**invoke_args)
        except (ValueError, TypeError) as error:
            return self._fail(str(error), tool_name, call_args)
        except Exception as error:
            logger.exception("FlightAgent search failed")
            return self._fail(f"Flight search failed ({type(error).__name__}).", tool_name, call_args)

        if isinstance(raw_result, dict) and raw_result.get("error"):
            return self._fail(str(raw_result["error"]), tool_name, call_args, data=raw_result, raw=raw_result)

        if action == "cheapest_dates":
            normalized = normalize_cheapest_dates_results(raw_result, default_currency=clean_currency)
            cheapest = normalized.get("cheapest") or {}
            summary = (
                f"Cheapest date for {from_airport} → {to_airport}: "
                f"**{cheapest.get('departure_date', 'N/A')}** at "
                f"**{clean_currency} {cheapest.get('price', 'N/A')}** "
                f"({normalized.get('dates_with_price', 0)} dates priced)."
            )
            return {
                "success": True,
                "data": normalized,
                "raw": raw_result,
                "summary": summary,
                "error": None,
                "tool_called": tool_name,
                "tool_args": call_args,
            }

        ranked = rank_flight_results(raw_result, limit=None, direct_only=direct_only, max_price=max_price)
        if ranked.get("error"):
            return self._fail(str(ranked["error"]), tool_name, call_args, data=ranked, raw=raw_result)

        summary = format_flight_summary_markdown(ranked, is_roundtrip=(action == "round_trip"), currency=clean_currency)
        return {
            "success": True,
            "data": ranked,
            "raw": raw_result,
            "summary": summary,
            "error": None,
            "tool_called": tool_name,
            "tool_args": call_args,
        }

__all__ = [
    "FLIGHT_AGENT_PROMPT",
    "FlightAgent",
    "cheapest_flight_dates",
    "deduplicate_flights",
    "extract_booking_url",
    "flight_tools",
    "format_flight_summary_markdown",
    "format_result",
    "get_flight_agent",
    "handle_flight_search",
    "normalize_cheapest_dates_results",
    "one_way_flight_search",
    "one_way_multi_airport_search",
    "rank_flight_results",
    "round_trip_flight_search",
    "round_trip_multi_airport_search",
    "validate_agent_date",
    "validate_airport",
    "validate_airport_list",
]