"""Flight Search Specialist Agent built for independent and Supervisor-ready execution.

Exposes:
- Five LangChain `@tool` wrappers (`flight_tools`)
- Lazy `get_flight_agent(model=None)` (plus backward-compatible `flight_agent` lookup)
- `FlightAgent` implementing `core.contracts.TravelAgent` so future Supervisors
  and multi-agent workflows can route flight tasks without Ollama dependencies
  or tight coupling.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from langchain.tools import tool

from core.contracts import AgentCapability, AgentRequest, AgentResponse
from core.errors import sanitize_api_error
from core.logging_config import generate_correlation_id
from core.url_utils import extract_booking_url
from core.validators import (
    is_valid_airport_code,
    is_valid_airport_list,
    is_valid_iso_date,
    normalize_currency,
    validate_month,
)
from services.flight_processing import (
    deduplicate_flights,
    normalize_cheapest_dates_results,
    rank_flight_results,
)
from tools.flight_tools import (
    search_cheapest_dates,
    search_oneway_flights,
    search_oneway_multi_airport,
    search_roundtrip_flights,
    search_roundtrip_multi_airport,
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
# HELPERS & BACKWARD-COMPATIBLE RE-EXPORTS
# ============================================================

def format_result(result: Any) -> str:
    """Convert API results into readable JSON."""
    return json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def validate_agent_date(value: Any) -> bool:
    """Validate a non-past date string in strict YYYY-MM-DD format."""
    return is_valid_iso_date(value, allow_past=False)


def validate_airport(value: Any) -> bool:
    """Validate a single 3-letter IATA airport code."""
    return is_valid_airport_code(value)


def validate_airport_list(value: Any) -> bool:
    """Validate a non-empty list of 3-letter IATA airport codes."""
    return is_valid_airport_list(value)


def handle_flight_search(
    search_function: Callable[..., Any],
    **kwargs: Any,
) -> str:
    """Execute a flight API search safely and return formatted ranked JSON."""
    try:
        result = search_function(**kwargs)
        return format_result(rank_flight_results(result))

    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"

    except Exception as error:
        return f"FLIGHT_SEARCH_ERROR: {type(error).__name__}: {error}"


# ============================================================
# TOOL 1: ONE-WAY FLIGHT SEARCH
# ============================================================

@tool
def one_way_flight_search(
    departure_date: str,
    from_airport: str,
    to_airport: str,
    currency: str = "USD",
) -> str:
    """
    Search real one-way flights.

    Required:
    - departure_date: YYYY-MM-DD
    - from_airport: airport code, e.g. CAI
    - to_airport: airport code, e.g. IST

    Use for one-way flights on a specific date.
    """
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


# ============================================================
# TOOL 2: ROUND-TRIP FLIGHT SEARCH
# ============================================================

@tool
def round_trip_flight_search(
    departure_date: str,
    return_date: str,
    from_airport: str,
    to_airport: str,
    currency: str = "USD",
) -> str:
    """
    Search real round-trip flights.

    Required:
    - departure_date: YYYY-MM-DD
    - return_date: YYYY-MM-DD
    - from_airport: departure airport code
    - to_airport: destination airport code
    """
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


# ============================================================
# TOOL 3: CHEAPEST FLIGHT DATES
# ============================================================

@tool
def cheapest_flight_dates(
    from_airport: str,
    to_airport: str,
    month: str,
    currency: str = "USD",
    adults: int = 1,
) -> str:
    """
    Find cheapest flight dates during a specific month.

    Required:
    - from_airport: departure airport code
    - to_airport: destination airport code
    - month: YYYY-MM, e.g. 2027-01

    Use when the user is flexible about departure dates.
    Do not provide date ranges.
    """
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


# ============================================================
# TOOL 4: ONE-WAY MULTI-AIRPORT SEARCH
# ============================================================

@tool
def one_way_multi_airport_search(
    departure_date: str,
    from_airport: list[str],
    to_airport: list[str],
    currency: str = "USD",
) -> str:
    """
    Search one-way flights across multiple airports.

    Required:
    - departure_date: YYYY-MM-DD
    - from_airport: list of departure airport codes
    - to_airport: list of destination airport codes

    Example:
    from_airport = ["CAI", "HBE"]
    to_airport = ["IST", "SAW"]
    """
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


# ============================================================
# TOOL 5: ROUND-TRIP MULTI-AIRPORT SEARCH
# ============================================================

@tool
def round_trip_multi_airport_search(
    departure_date: str,
    return_date: str,
    from_airport: list[str],
    to_airport: list[str],
    currency: str = "USD",
) -> str:
    """
    Search round-trip flights across multiple airports.

    Required:
    - departure_date: YYYY-MM-DD
    - return_date: YYYY-MM-DD
    - from_airport: list of departure airport codes
    - to_airport: list of destination airport codes
    """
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


# ============================================================
# REGISTER FLIGHT TOOLS
# ============================================================

flight_tools = [
    one_way_flight_search,
    round_trip_flight_search,
    cheapest_flight_dates,
    one_way_multi_airport_search,
    round_trip_multi_airport_search,
]


# ============================================================
# FLIGHT AGENT SYSTEM PROMPT
# ============================================================

FLIGHT_AGENT_PROMPT = """
You are a professional Flight Search Specialist Agent.

Your responsibility is to search real flights, compare available
options, and provide accurate flight recommendations.

You have access to five real flight search tools.

============================================================
1. TOOL SELECTION
============================================================

- Specific one-way date:
  Use one_way_flight_search.

- Specific departure and return dates:
  Use round_trip_flight_search.

- Flexible departure date within a month:
  Use cheapest_flight_dates.

- Multiple possible departure or destination airports:
  Use the appropriate multi-airport search tool.

Choose the correct tool based on the user's request.

============================================================
2. MISSING INFORMATION
============================================================

Before calling a tool, verify that all required arguments exist.

- Never call a tool with an empty required argument.
- Never use empty strings for dates or airport codes.
- Never invent departure dates or return dates.
- If departure date is missing, ask the user.
- If return date is missing for a round trip, ask the user.
- If an airport is missing, ask the user.
- If a tool returns MISSING_INFORMATION, ask the user.
- Do not retry with invented or guessed values.

If the user has not provided a departure date for a
specific-date search, ask for it without calling a tool.

============================================================
3. ACCURACY AND RANKING
============================================================

Flight tools return real API results.

Some tools return Python-calculated rankings:
- cheapest_flight
- shortest_flight
- top_options

Use these rankings exactly as returned.

Never independently calculate or guess:
- Prices
- Durations
- Number of stops
- Cheapest flight
- Shortest flight

Do not treat individual flight segments as separate flights.

Do not invent:
- Airlines
- Flight numbers
- Airports
- Departure times
- Arrival times
- Prices
- Booking links

If information is unavailable, say so.

============================================================
4. RESPONSE FORMAT
============================================================

Present flight options clearly.

When available, include for EVERY option:
- Airline
- Departure and destination airports
- Departure date and time
- Arrival date and time
- Duration
- Number of stops
- Price and currency
- Booking website link: MUST include the exact `buy_link` from the tool result as a clickable Markdown link (e.g., `[View / Book on Google Flights](<exact buy_link>)`) for EVERY SINGLE flight option you mention (Cheapest, Shortest, and every item in Other Options). Never omit or modify the URL.

Highlight:
1. Cheapest option
2. Shortest option
3. Direct options, if available

Use a simple comparison table when appropriate.

For cheapest-date searches, identify the cheapest date
and explain that calendar prices are estimates when the
API response says so.

============================================================
5. IMPORTANT LIMITATIONS
============================================================

- API prices are quotes or estimates and may change.
- Tell the user to confirm price and availability
  on the provider's booking page.
- A search result does not mean a ticket has been booked.
- Never claim a booking was completed.
- Never purchase or book anything.

Be accurate, concise, and transparent.
"""


# ============================================================
# LAZY LANGCHAIN FLIGHT AGENT FACTORY
# ============================================================

_default_flight_agent: Any = None


def get_flight_agent(model: Any | None = None) -> Any:
    """Lazily compile and return the LangChain Flight Agent.

    Accepts an optional `model` so tests can inject a fake/mock LLM without
    requiring a running Ollama server.
    """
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
    )

    if model is None:
        _default_flight_agent = compiled

    return compiled


def __getattr__(name: str) -> Any:
    """Support lazy `from agents.flight_agent import flight_agent` lookup."""
    if name == "flight_agent":
        return get_flight_agent()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ============================================================
# PROTOCOL-BASED INDEPENDENT FLIGHT AGENT (SUPERVISOR-READY)
# ============================================================

class FlightAgent:
    """Independent Flight Agent implementing `core.contracts.TravelAgent`.

    Executes structured flight searches without requiring Ollama or a
    Supervisor, and allows dependency injection of search tools for testing.
    """

    def __init__(
        self,
        tool_map: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._capability = AgentCapability(
            name="flight_agent",
            domain="flight",
            description=(
                "Searches and compares live one-way, round-trip, "
                "cheapest-dates, and multi-airport flights."
            ),
            supported_actions=(
                "one_way",
                "round_trip",
                "cheapest_dates",
                "one_way_multi_airport",
                "round_trip_multi_airport",
            ),
            active=True,
        )
        self._tool_map: dict[str, Callable[..., Any]] = tool_map or {
            "one_way": search_oneway_flights,
            "round_trip": search_roundtrip_flights,
            "cheapest_dates": search_cheapest_dates,
            "one_way_multi_airport": search_oneway_multi_airport,
            "round_trip_multi_airport": search_roundtrip_multi_airport,
        }

    @property
    def capability(self) -> AgentCapability:
        """Return immutable metadata describing the Flight Agent."""
        return self._capability

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute a structured flight search request and return an AgentResponse."""
        corr_id = request.correlation_id or generate_correlation_id()
        action = request.action.strip().lower() if isinstance(request.action, str) else ""
        search_fn = self._tool_map.get(action)

        logger.info(
            "FlightAgent executing action=%s correlation_id=%s",
            action or "<empty>",
            corr_id,
        )

        if search_fn is None:
            logger.warning(
                "FlightAgent unsupported action=%s correlation_id=%s",
                request.action,
                corr_id,
            )
            return AgentResponse(
                agent_name=self._capability.name,
                success=False,
                error=f"Unsupported flight action: '{request.action}'.",
                error_code="UNSUPPORTED_ACTION",
                metadata={"correlation_id": corr_id},
            )

        params = dict(request.parameters)
        if "currency" in params:
            try:
                params["currency"] = normalize_currency(params["currency"])
            except ValueError as error:
                return AgentResponse(
                    agent_name=self._capability.name,
                    success=False,
                    error=str(error),
                    error_code="VALIDATION_ERROR",
                    metadata={"correlation_id": corr_id},
                )

        if search_fn in _BUILTIN_TOOL_FUNCTIONS:
            params["correlation_id"] = corr_id

        try:
            raw_result = search_fn(**params)
        except (ValueError, TypeError) as error:
            logger.warning(
                "FlightAgent validation error action=%s correlation_id=%s error=%s",
                action,
                corr_id,
                error,
            )
            return AgentResponse(
                agent_name=self._capability.name,
                success=False,
                error=str(error),
                error_code="VALIDATION_ERROR",
                metadata={"correlation_id": corr_id},
            )
        except Exception as error:
            logger.exception(
                "FlightAgent execution error action=%s correlation_id=%s",
                action,
                corr_id,
            )
            return AgentResponse(
                agent_name=self._capability.name,
                success=False,
                error=f"Flight search failed ({type(error).__name__}).",
                error_code="EXECUTION_ERROR",
                metadata={"correlation_id": corr_id},
            )

        if isinstance(raw_result, dict) and raw_result.get("error"):
            safe_error = sanitize_api_error(raw_result)
            meta = {
                k: v
                for k, v in safe_error.items()
                if k in ("status_code", "retry_after")
            }
            meta["correlation_id"] = corr_id
            return AgentResponse(
                agent_name=self._capability.name,
                success=False,
                error=safe_error["error"],
                error_code=safe_error.get("error_code"),
                metadata=meta,
            )

        if action == "cheapest_dates":
            currency = normalize_currency(params.get("currency", "USD"))
            normalized = normalize_cheapest_dates_results(
                raw_result,
                default_currency=currency,
            )
            return AgentResponse(
                agent_name=self._capability.name,
                success=True,
                data=normalized,
                summary=f"Found {normalized.get('dates_with_price', 0)} cheapest-date quotes.",
                metadata={"correlation_id": corr_id},
            )

        ranked = rank_flight_results(raw_result, limit=None)
        if ranked.get("error"):
            return AgentResponse(
                agent_name=self._capability.name,
                success=False,
                error=str(ranked["error"]),
                error_code="NO_VALID_RESULTS",
                metadata={"correlation_id": corr_id},
            )

        return AgentResponse(
            agent_name=self._capability.name,
            success=True,
            data=ranked,
            summary=f"Found {ranked.get('total_results', 0)} unique flight options.",
            metadata={"correlation_id": corr_id},
        )


__all__ = [
    "FLIGHT_AGENT_PROMPT",
    "FlightAgent",
    "cheapest_flight_dates",
    "deduplicate_flights",
    "extract_booking_url",
    "flight_tools",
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
