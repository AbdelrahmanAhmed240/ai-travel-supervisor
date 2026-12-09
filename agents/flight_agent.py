import json
from config import get_llm
from tools.flight_tools import (
    normalize_cheapest_dates_results,
    normalize_currency,
    rank_flight_results,
    search_cheapest_dates,
    search_oneway_flights,
    search_oneway_multi_airport,
    search_roundtrip_flights,
    search_roundtrip_multi_airport,
)

create_agent = None

_LLM_FLIGHT_FIELDS = (
    "airline",
    "departure_flight_airline",
    "return_flight_airline",
    "from_airport",
    "to_airport",
    "price",
    "total_price",
    "price_as_number",
    "total_price_as_number",
    "currency",
    "duration",
    "total_duration_seconds",
    "stops",
    "total_stops",
    "departure_description",
    "arrival_description",
    "departure_flight_departure_description",
    "departure_flight_arrival_description",
    "buy_link",
)


def _compact_flight(item):
    if not isinstance(item, dict):
        return item
    return {k: item[k] for k in _LLM_FLIGHT_FIELDS if item.get(k) is not None}


def format_result(result):
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)


def _run_flight_tool(fn, *args, is_calendar=False, **kwargs):
    try:
        res = fn(*args, **kwargs)
        if is_calendar:
            return format_result(normalize_cheapest_dates_results(res))
        ranked = rank_flight_results(res, limit=3)
        if isinstance(ranked, dict) and not ranked.get("error"):
            ranked = {
                **ranked,
                "cheapest_flight": _compact_flight(ranked.get("cheapest_flight")),
                "shortest_flight": _compact_flight(ranked.get("shortest_flight")),
                "top_options": [_compact_flight(f) for f in (ranked.get("top_options") or [])],
            }
        return format_result(ranked)
    except ValueError as err:
        return f"MISSING_INFORMATION: {err}"
    except Exception as err:
        return f"FLIGHT_SEARCH_ERROR: {type(err).__name__}: {err}"


_cached_flight_tools = None


def _get_flight_tools():
    global _cached_flight_tools
    if _cached_flight_tools is not None:
        return _cached_flight_tools

    from langchain.tools import tool

    @tool
    def one_way_flight_search(
        departure_date: str,
        from_airport: str,
        to_airport: str,
        currency: str = "USD",
        max_stops: int | None = None,
        max_price: int | None = None,
    ):
        """Search one-way flights for a specific date. Omit max_stops and max_price unless the user asks for them."""
        return _run_flight_tool(
            search_oneway_flights,
            departure_date=departure_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
            max_stops=max_stops,
            max_price=None if (max_price is not None and max_price <= 0) else max_price,
        )

    @tool
    def round_trip_flight_search(
        departure_date: str,
        return_date: str,
        from_airport: str,
        to_airport: str,
        currency: str = "USD",
        max_stops: int | None = None,
        max_price: int | None = None,
    ):
        """Search round-trip flights. Omit max_stops and max_price unless the user asks for them."""
        return _run_flight_tool(
            search_roundtrip_flights,
            departure_date=departure_date,
            return_date=return_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
            max_stops=max_stops,
            max_price=None if (max_price is not None and max_price <= 0) else max_price,
        )

    @tool
    def cheapest_flight_dates(
        from_airport: str,
        to_airport: str,
        month: str,
        currency: str = "USD",
        adults: int = 1,
    ):
        """Find the cheapest flight dates in a specific month (YYYY-MM)."""
        return _run_flight_tool(
            search_cheapest_dates,
            is_calendar=True,
            from_airport=from_airport,
            to_airport=to_airport,
            month=month,
            currency=currency,
            adults=adults,
        )

    @tool
    def one_way_multi_airport_search(
        departure_date: str,
        from_airport: list[str],
        to_airport: list[str],
        currency: str = "USD",
    ):
        """Search one-way flights across multiple airports."""
        return _run_flight_tool(
            search_oneway_multi_airport,
            departure_date=departure_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
        )

    @tool
    def round_trip_multi_airport_search(
        departure_date: str,
        return_date: str,
        from_airport: list[str],
        to_airport: list[str],
        currency: str = "USD",
    ):
        """Search round-trip flights across multiple airports."""
        return _run_flight_tool(
            search_roundtrip_multi_airport,
            departure_date=departure_date,
            return_date=return_date,
            from_airport=from_airport,
            to_airport=to_airport,
            currency=currency,
        )

    _cached_flight_tools = {
        "one_way_flight_search": one_way_flight_search,
        "round_trip_flight_search": round_trip_flight_search,
        "cheapest_flight_dates": cheapest_flight_dates,
        "one_way_multi_airport_search": one_way_multi_airport_search,
        "round_trip_multi_airport_search": round_trip_multi_airport_search,
    }
    return _cached_flight_tools


FLIGHT_AGENT_PROMPT = """
You are a Flight Search Specialist.

Your job is to help users find flights.

Rules:
1. Handle flight requests only.
2. Ask for missing information before searching.
3. Always pass 3-letter uppercase IATA codes (e.g., `CAI`, `LHR`); use `one_way_flight_search` or `round_trip_flight_search` for single routes.
4. NEVER pass `max_stops` or `max_price` (leave them unset/null) unless the user explicitly asks for direct/nonstop flights, fewer stops, or a budget limit.
5. Use real tool results. Never invent prices, airlines, or availability.
6. Keep replies concise (at most 3 bullet points) highlighting the best options with price and currency.
7. Provide booking links only when returned by the tools.
8. Never claim that a flight has been booked.
"""

_default_flight_agent = None


def get_flight_agent(model=None):
    global _default_flight_agent
    if model is None and _default_flight_agent is not None:
        return _default_flight_agent
    factory = create_agent
    if factory is None:
        from langchain.agents import create_agent as factory
    agent = factory(
        model=model or get_llm(),
        tools=list(_get_flight_tools().values()),
        system_prompt=FLIGHT_AGENT_PROMPT,
        name="flight_agent",
    )
    if model is None:
        _default_flight_agent = agent
    return agent


_TOOL_NAMES = (
    "one_way_flight_search",
    "round_trip_flight_search",
    "cheapest_flight_dates",
    "one_way_multi_airport_search",
    "round_trip_multi_airport_search",
)


def __getattr__(name):
    if name == "flight_agent":
        return get_flight_agent()
    if name == "flight_tools":
        return list(_get_flight_tools().values())
    if name in _TOOL_NAMES:
        return _get_flight_tools()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FlightAgent:
    """Direct search wrapper used by Streamlit Search Now."""

    def __init__(self, tool_map=None):
        self._tool_map = tool_map or {
            "one_way": search_oneway_flights,
            "round_trip": search_roundtrip_flights,
            "cheapest_dates": search_cheapest_dates,
        }

    def search(
        self,
        *,
        from_airport,
        to_airport,
        trip_type="One-way",
        departure_date=None,
        return_date=None,
        month=None,
        adults=1,
        travel_class="Economy",
        direct_only=False,
        max_price=None,
        currency="USD",
        correlation_id=None,
    ):
        try:
            curr = normalize_currency(currency)
        except ValueError as err:
            return {"success": False, "data": None, "raw": None, "summary": "", "error": str(err), "tool_called": "flight_validation", "tool_args": {}}

        extra = {"currency": curr}
        if adults and adults > 1:
            extra["adults"] = adults
        if travel_class and travel_class.lower() != "economy":
            extra["travel_class"] = travel_class.lower()

        mode = trip_type.strip().lower()
        if mode == "cheapest dates":
            action, tool_name = "cheapest_dates", "search_cheapest_dates"
            args = {"from_airport": from_airport, "to_airport": to_airport, "month": month or "", **extra}
        elif mode == "round-trip" or (return_date and mode != "one-way"):
            action, tool_name = "round_trip", "search_roundtrip_flights"
            args = {"departure_date": departure_date or "", "return_date": return_date or "", "from_airport": from_airport, "to_airport": to_airport, **extra}
        else:
            action, tool_name = "one_way", "search_oneway_flights"
            args = {"departure_date": departure_date or "", "from_airport": from_airport, "to_airport": to_airport, **extra}

        try:
            call_args = {**args, "correlation_id": correlation_id} if correlation_id else dict(args)
            raw = self._tool_map[action](**call_args)
        except Exception as err:
            return {"success": False, "data": None, "raw": None, "summary": "", "error": str(err), "tool_called": tool_name, "tool_args": args}

        if isinstance(raw, dict) and raw.get("error"):
            return {"success": False, "data": raw, "raw": raw, "summary": "", "error": str(raw["error"]), "tool_called": tool_name, "tool_args": args}

        data = normalize_cheapest_dates_results(raw, curr) if action == "cheapest_dates" else rank_flight_results(raw, limit=None, direct_only=direct_only, max_price=max_price)
        if data.get("error"):
            return {"success": False, "data": data, "raw": raw, "summary": "", "error": str(data["error"]), "tool_called": tool_name, "tool_args": args}

        return {"success": True, "data": data, "raw": raw, "summary": "", "error": None, "tool_called": tool_name, "tool_args": args}
