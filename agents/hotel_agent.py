"""Hotel Search Specialist Agent connected to Nuitée LiteAPI v3.0 tools."""
from __future__ import annotations
import json
import logging
from typing import Any, Callable
from langchain.tools import tool
from tools.hotel_tools import parse_hotel_rates_response, search_hotel_rates

logger = logging.getLogger(__name__)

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
) -> str:
    """Search real hotel rates and availability via the Nuitée API.

    Required:
    - checkin: YYYY-MM-DD
    - checkout: YYYY-MM-DD
    - city_name: destination city, e.g. London
    - country_code: 2-letter ISO country code, e.g. GB
    """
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
        processed = parse_hotel_rates_response(
            raw,
            default_currency=currency,
            checkin=checkin,
            checkout=checkout,
            refundable_only=refundable_only,
        )
        if processed.get("error"):
            return json.dumps(processed, ensure_ascii=False, indent=2, default=str)

        compact = {
            "total_results": processed.get("total_results", 0),
            "sandbox": processed.get("sandbox", False),
            "nights": processed.get("nights"),
            "sorted_order": "lowest_to_highest_total_stay_price",
            "price_comparison_scope": processed.get("price_comparison_scope"),
            "hotels": [
                {
                    "name": h["name"],
                    "currency": h["currency"],
                    "base_price": h.get("base_price"),
                    "included_taxes_amount": h.get("included_taxes_amount"),
                    "excluded_taxes_amount": h.get("excluded_taxes_amount"),
                    "total_price": h.get("total_price", h["best_price"]),
                    "nights": h.get("nights"),
                    "room_name": h["room_name"],
                    "board_name": h["board_name"],
                    "refundable": h["refundable"],
                    "rating": h.get("rating"),
                    "stars": h.get("stars"),
                    "offers_compared_count": h.get("offers_compared_count", 1),
                    "booking_url": h.get("booking_url"),
                }
                for h in (processed.get("hotels") or [])[:5]
            ],
        }
        return json.dumps(compact, ensure_ascii=False, indent=2, default=str)
    except ValueError as error:
        return f"MISSING_INFORMATION: {error}"
    except Exception as error:
        return f"HOTEL_SEARCH_ERROR: {type(error).__name__}: {error}"

hotel_tools = [hotel_rates_search]

HOTEL_AGENT_PROMPT = """
You are a Hotel Search Specialist Agent.
Handle ONLY hotels. Ignore any flight requests in the conversation.
Call `hotel_rates_search` using exact argument names: `checkin` (YYYY-MM-DD), `checkout` (YYYY-MM-DD), `city_name`, `country_code` (2-letter ISO like 'GB'), `adults` (integer), `rooms` (integer), `currency`.
Only report real hotel names, currencies, base vs tax breakdown, total stay prices,
ratings, meal plans, and cancellation policies returned by `hotel_rates_search`.
If `hotel_rates_search` returns an error or empty list, report only that and do not invent sample hotels.
Never claim a rate is the cheapest in the market (only lowest among Nuitée offers compared).
If booking_url is null, state honestly that Nuitée API does not provide consumer booking links—never invent URLs.
"""

_default_hotel_agent: Any = None

def get_hotel_agent(model: Any | None = None) -> Any:
    """Lazily compile and return the LangChain Hotel Agent."""
    global _default_hotel_agent

    if model is None and _default_hotel_agent is not None:
        return _default_hotel_agent

    from langchain.agents import create_agent
    from config import get_llm

    resolved_model = model if model is not None else get_llm()
    compiled = create_agent(
        model=resolved_model,
        tools=hotel_tools,
        system_prompt=HOTEL_AGENT_PROMPT,
        name="hotel_agent",
    )

    if model is None:
        _default_hotel_agent = compiled

    return compiled

def __getattr__(name: str) -> Any:
    """Support lazy `from agents.hotel_agent import hotel_agent` lookup."""
    if name == "hotel_agent":
        return get_hotel_agent()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def format_hotel_summary_markdown(processed: dict[str, Any], max_items: int = 5) -> str:
    """Format processed Nuitée hotel results into concise, truthful Markdown."""
    hotels = processed.get("hotels") or []
    if not hotels:
        note = processed.get("fallback_note")
        if note:
            return f"No available hotel rates matched your criteria. ({note})"
        return "No available hotel rates matched your criteria."

    nights = processed.get("nights")
    stay_label = f"{nights}-night stay" if nights else "entire stay"
    lines: list[str] = [
        f"Found **{len(hotels)}** available hotel options (sorted lowest to highest total for {stay_label}):"
    ]
    cheapest = processed.get("cheapest_hotel")
    if isinstance(cheapest, dict):
        lines.append(
            f"- **Lowest Returned Offer:** {cheapest['name']} — **{cheapest['currency']} {cheapest['best_price']:.2f}** total "
            f"({cheapest['room_name']}, {cheapest['board_name']}; {cheapest.get('offers_compared_count', 1)} offer(s) compared)"
        )

    highest = processed.get("highest_rated_hotel")
    if isinstance(highest, dict) and highest.get("rating") is not None:
        lines.append(
            f"- **Highest Rated:** {highest['name']} (Rating {highest['rating']}) — "
            f"**{highest['currency']} {highest['best_price']:.2f}** total"
        )

    lines.append("")
    for idx, hotel in enumerate(hotels[:max_items], start=1):
        rating_str = f" · Rating {hotel['rating']}" if hotel.get("rating") is not None else ""
        stars_str = f" ({int(hotel['stars'])}★)" if hotel.get("stars") else ""
        refund_str = "Refundable" if hotel.get("refundable") else "Non-refundable"
        address_str = f" — {hotel['address']}" if hotel.get("address") else ""
        base = hotel.get("base_price")
        inc_tax = hotel.get("included_taxes_amount")
        exc_tax = hotel.get("excluded_taxes_amount")
        tax_bits: list[str] = []
        if base is not None:
            tax_bits.append(f"Base: {hotel['currency']} {base:.2f}")
        if inc_tax is not None:
            tax_bits.append(f"Included taxes/fees: {hotel['currency']} {inc_tax:.2f}")
        if exc_tax:
            tax_bits.append(f"Payable at property: {hotel['currency']} {exc_tax:.2f}")
        breakdown = f" ({' · '.join(tax_bits)})" if tax_bits else ""
        booking_line = (
            f"[Book Hotel]({hotel['booking_url']})"
            if hotel.get("booking_url")
            else "Booking link unavailable (Nuitée LiteAPI does not provide consumer booking URLs)"
        )
        lines.append(
            f"{idx}. **{hotel['name']}**{stars_str}{rating_str}{address_str}\n"
            f"   - Room: {hotel['room_name']} · Meal: {hotel['board_name']} · {refund_str} "
            f"({hotel.get('offers_compared_count', 1)} offer(s) compared)\n"
            f"   - Stay Total: **{hotel['currency']} {hotel['best_price']:.2f}**{breakdown}\n"
            f"   - {booking_line}"
        )

    scope_note = processed.get("price_comparison_scope")
    if scope_note:
        lines.append(f"\n*Scope: {scope_note}*")
    if processed.get("sandbox"):
        lines.append("*Note: Prices returned from Nuitée sandbox; confirm final availability at prebook.*")

    return "\n".join(lines)

class HotelAgent:
    """Simple Hotel Agent connecting Nuitée tools and response processing."""

    def __init__(self, search_fn: Callable[..., dict[str, Any]] | None = None) -> None:
        self._search_fn = search_fn or search_hotel_rates

    @staticmethod
    def _fail(error: str, tool_args: dict[str, Any], data: Any = None) -> dict[str, Any]:
        return {
            "success": False,
            "data": data,
            "summary": "",
            "error": error,
            "tool_called": "search_hotel_rates",
            "tool_args": tool_args,
        }

    def search(
        self,
        *,
        checkin: str,
        checkout: str,
        city_name: str | None = None,
        country_code: str | None = None,
        iata_code: str | None = None,
        ai_search: str | None = None,
        adults: int = 2,
        children_ages: list[int] | None = None,
        rooms: int = 1,
        currency: str = "USD",
        guest_nationality: str = "US",
        max_budget: float | None = None,
        refundable_only: bool = False,
        min_rating: float | None = None,
        meal_plan: str | None = None,
        sort_by: str = "cheapest",
        session_id: str | None = None,
        limit: int = 10,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a validated hotel search and return processed results + summary."""
        tool_args: dict[str, Any] = {
            "checkin": checkin,
            "checkout": checkout,
            "adults": adults,
            "rooms": rooms,
            "currency": currency,
            "guest_nationality": guest_nationality,
            "limit": limit,
        }
        optional_args = {
            "children_ages": children_ages,
            "city_name": city_name,
            "country_code": country_code,
            "iata_code": iata_code,
            "ai_search": ai_search,
            "refundable_only": True if refundable_only else None,
            "min_rating": min_rating if min_rating is not None and min_rating > 0 else None,
            "session_id": session_id,
        }
        for key, value in optional_args.items():
            if value:
                tool_args[key] = value

        call_kwargs = dict(tool_args)
        if correlation_id and self._search_fn is search_hotel_rates:
            call_kwargs["correlation_id"] = correlation_id

        try:
            raw = self._search_fn(**call_kwargs)
        except (ValueError, TypeError) as error:
            return self._fail(str(error), tool_args)
        except Exception as error:
            logger.exception("HotelAgent search failed")
            return self._fail(f"Hotel search failed ({type(error).__name__}).", tool_args)

        if isinstance(raw, dict) and raw.get("error"):
            return self._fail(str(raw["error"]), tool_args, data=raw)

        processed = parse_hotel_rates_response(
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
        return {
            "success": True,
            "data": processed,
            "summary": format_hotel_summary_markdown(processed),
            "error": None,
            "tool_called": "search_hotel_rates",
            "tool_args": tool_args,
        }

__all__ = [
    "HOTEL_AGENT_PROMPT",
    "HotelAgent",
    "format_hotel_summary_markdown",
    "get_hotel_agent",
    "hotel_rates_search",
    "hotel_tools",
]