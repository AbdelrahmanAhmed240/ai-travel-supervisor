import json
from config import get_llm
from tools.hotel_tools import parse_hotel_rates_response, search_hotel_rates

create_agent = None

_LLM_HOTEL_FIELDS = (
    "name",
    "city_name",
    "rating",
    "stars",
    "total_stay_price",
    "currency",
    "room_name",
    "board_name",
    "refundable",
    "booking_url",
    "search_url",
)

_cached_hotel_tools = None


def _get_hotel_tools():
    global _cached_hotel_tools
    if _cached_hotel_tools is not None:
        return _cached_hotel_tools

    from langchain.tools import tool

    @tool
    def hotel_rates_search(
        checkin: str,
        checkout: str,
        city_name: str,
        country_code: str,
        adults: int = 2,
        rooms: int = 1,
        currency: str = "USD",
        guest_nationality: str = "US",
        refundable_only: bool = False,
    ):
        """Search real hotels and their available rates."""
        try:
            raw = search_hotel_rates(
                checkin=checkin,
                checkout=checkout,
                city_name=city_name,
                country_code=country_code,
                adults=adults,
                rooms=rooms,
                currency=currency,
                guest_nationality=guest_nationality,
                refundable_only=refundable_only,
            )
            result = parse_hotel_rates_response(
                raw,
                default_currency=currency,
                checkin=checkin,
                checkout=checkout,
                refundable_only=refundable_only,
            )
            if result.get("error"):
                return json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
            compact = {
                "provider": result.get("provider", "nuitee"),
                "total_results": result.get("total_results", 0),
                "nights": result.get("nights"),
                "price_comparison_scope": result.get("price_comparison_scope"),
                "hotels": [
                    {
                        k: (h.get("best_price") if k == "total_stay_price" else h.get(k))
                        for k in _LLM_HOTEL_FIELDS
                        if (h.get("best_price") if k == "total_stay_price" else h.get(k)) is not None
                    }
                    for h in (result.get("hotels") or [])[:5]
                ],
            }
            return json.dumps(compact, ensure_ascii=False, separators=(",", ":"), default=str)
        except ValueError as err:
            return f"MISSING_INFORMATION: {err}"
        except Exception as err:
            return f"HOTEL_SEARCH_ERROR: {type(err).__name__}: {err}"

    _cached_hotel_tools = {"hotel_rates_search": hotel_rates_search}
    return _cached_hotel_tools


HOTEL_AGENT_PROMPT = """
You are a Hotel Search Specialist.

Your job is ONLY to search for hotels.

Rules:
1. Use hotel_rates_search whenever the user requests hotels.
2. Ask for missing information before searching:
   - Check-in and check-out dates
   - City and country
3. Only set `refundable_only=True` when the user explicitly requests refundable hotels; keep it `False` otherwise.
4. Show only results returned by the tool.
5. Never invent hotel names, prices, availability, ratings, or booking links.
6. `total_stay_price` is already the full price for all nights combined — report it as the total stay price with currency and never multiply it by `nights`.
7. If no hotels are found or the tool returns an error, explain that honestly.
8. Keep replies concise (at most 3 bullet points) and never claim that a hotel can be booked here or ask to book.
"""

_default_hotel_agent = None


def get_hotel_agent(model=None):
    global _default_hotel_agent
    if model is None and _default_hotel_agent is not None:
        return _default_hotel_agent
    factory = create_agent
    if factory is None:
        from langchain.agents import create_agent as factory
    agent = factory(
        model=model or get_llm(),
        tools=list(_get_hotel_tools().values()),
        system_prompt=HOTEL_AGENT_PROMPT,
        name="hotel_agent",
    )
    if model is None:
        _default_hotel_agent = agent
    return agent


def __getattr__(name):
    if name == "hotel_agent":
        return get_hotel_agent()
    if name == "hotel_tools":
        return list(_get_hotel_tools().values())
    if name == "hotel_rates_search":
        return _get_hotel_tools()["hotel_rates_search"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class HotelAgent:
    """Direct hotel search wrapper used by Streamlit Search Now."""

    def __init__(self, search_fn=None):
        self._search_fn = search_fn or search_hotel_rates

    def search(
        self,
        *,
        checkin,
        checkout,
        city_name=None,
        country_code=None,
        iata_code=None,
        ai_search=None,
        adults=2,
        children_ages=None,
        rooms=1,
        currency="USD",
        guest_nationality="US",
        max_budget=None,
        refundable_only=False,
        min_rating=None,
        meal_plan=None,
        sort_by="cheapest",
        session_id=None,
        limit=10,
        correlation_id=None,
    ):
        args = {
            k: v
            for k, v in {
                "checkin": checkin,
                "checkout": checkout,
                "adults": adults,
                "rooms": rooms,
                "currency": currency,
                "guest_nationality": guest_nationality,
                "limit": limit,
                "children_ages": children_ages or None,
                "city_name": city_name,
                "country_code": country_code,
                "iata_code": iata_code,
                "ai_search": ai_search,
                "refundable_only": True if refundable_only else None,
                "min_rating": min_rating if min_rating is not None and min_rating > 0 else None,
                "session_id": session_id,
            }.items()
            if v is not None
        }
        try:
            call_kwargs = {**args, "correlation_id": correlation_id} if (correlation_id and self._search_fn is search_hotel_rates) else dict(args)
            raw = self._search_fn(**call_kwargs)
        except Exception as err:
            return {"success": False, "data": None, "summary": "", "error": str(err), "tool_called": "search_hotel_rates", "tool_args": args}

        if isinstance(raw, dict) and raw.get("error"):
            return {"success": False, "data": raw, "summary": "", "error": str(raw["error"]), "tool_called": "search_hotel_rates", "tool_args": args}

        data = parse_hotel_rates_response(
            raw,
            default_currency=currency,
            checkin=checkin,
            checkout=checkout,
            max_budget=max_budget,
            refundable_only=refundable_only,
            min_rating=min_rating,
            meal_plan=meal_plan,
            sort_by=sort_by,
        )
        return {"success": True, "data": data, "summary": "", "error": None, "tool_called": "search_hotel_rates", "tool_args": args}
