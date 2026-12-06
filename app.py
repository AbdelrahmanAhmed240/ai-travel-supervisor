"""Voyage AI — Multi-Agent Flight & Hotel Travel Application (Streamlit)."""
from __future__ import annotations
import html
import logging
import textwrap
import uuid
from datetime import date, datetime, timedelta
from typing import Any
import streamlit as st
from agents.flight_agent import FlightAgent
from agents.hotel_agent import HotelAgent
from config import get_nuitee_api_key, get_rapidapi_key
from supervisor.travel_supervisor import ask_supervisor
from tools.flight_tools import (
    extract_booking_url,
    extract_currency_from_flight,
    is_valid_http_url,
    normalize_cheapest_dates_results,
    normalize_currency,
    rank_flight_results,
)
from utils.airports import (
    AIRPORT_CODES,
    AIRPORTS_BY_CODE,
    format_airport_option,
    get_hotel_destinations,
)
from utils.flight_cache import execute_flight_search

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
logger = logging.getLogger(__name__)

# =====================================================
# PAGE CONFIG & CONSTANTS
# =====================================================
SUPPORTED_CURRENCIES: tuple[str, ...] = ("USD", "EUR", "EGP", "GBP", "SAR", "AED")
TRIP_TYPES: tuple[str, ...] = ("One-way", "Round-trip", "Cheapest dates")
TRAVEL_CLASSES: tuple[str, ...] = ("Economy", "Premium Economy", "Business", "First")
GUEST_NATIONALITIES: tuple[str, ...] = (
    "US",
    "EG",
    "GB",
    "SA",
    "AE",
    "FR",
    "DE",
    "CA",
    "TR",
    "IN",
)

def _build_cached_flight_agent() -> FlightAgent:
    """Create a FlightAgent whose single-route searches reuse the 5m TTL cache."""
    return FlightAgent(
        tool_map={
            "one_way": lambda **kw: execute_flight_search(trip_type="One-way", **kw)[0],
            "round_trip": lambda **kw: execute_flight_search(trip_type="Round-trip", **kw)[0],
            "cheapest_dates": lambda **kw: execute_flight_search(
                trip_type="Cheapest dates", **kw
            )[0],
        }
    )

def _init_session_state() -> None:
    """Initialize Streamlit session state cleanly."""
    if "chat_thread_id" not in st.session_state:
        st.session_state.chat_thread_id = uuid.uuid4().hex
    defaults: dict[str, Any] = {
        "select_flight_agent": True,
        "select_hotel_agent": False,
        "flight_search_result": None,
        "flight_search_meta": None,
        "hotel_search_result": None,
        "hotel_search_meta": None,
        "last_auto_prompt": "",
        "chat_input_text": "",
        "chat_input_user_edited": False,
        "clear_chat_input_next_run": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    for list_key in ("chat_messages", "search_activity"):
        if list_key not in st.session_state:
            st.session_state[list_key] = []


def _build_flight_meta(flight_inputs: dict[str, Any]) -> dict[str, Any]:
    """Build display metadata for direct flight search results."""
    schedule = (
        f"{flight_inputs['departure_date']} → {flight_inputs['return_date']}"
        if flight_inputs.get("return_date") and flight_inputs["trip_type"] == "Round-trip"
        else (flight_inputs.get("month") or flight_inputs["departure_date"])
    )
    return {
        "trip_type": flight_inputs["trip_type"],
        "origin": flight_inputs["from_airport"],
        "destination": flight_inputs["to_airport"],
        "schedule": schedule,
        "currency": flight_inputs["currency"],
        "direct_only": flight_inputs["direct_only"],
    }

def _toggle_agent(state_key: str) -> None:
    """Toggle an agent selection boolean safely before rerun."""
    st.session_state[state_key] = not bool(st.session_state.get(state_key, False))

def _on_chat_input_change() -> None:
    """Track whether the user manually customized the unified chat input."""
    current = st.session_state.get("chat_input_text", "").strip()
    auto = st.session_state.get("last_auto_prompt", "").strip()
    st.session_state.chat_input_user_edited = current != auto

def _sync_prompt_to_chat() -> None:
    """Restore the latest form-generated prompt into the unified chat input."""
    st.session_state.chat_input_text = st.session_state.get("last_auto_prompt", "")
    st.session_state.chat_input_user_edited = False

# =====================================================
# HELPERS & PROMPT GENERATOR
# =====================================================
def render_html(content: str) -> None:
    """Render HTML markup cleanly inside Streamlit without accidental code blocks."""
    cleaned = "\n".join(line.strip() for line in textwrap.dedent(content).splitlines())
    st.markdown(cleaned.strip(), unsafe_allow_html=True)

def get_upcoming_months(count: int = 12) -> list[tuple[str, str]]:
    """Return `(YYYY-MM, 'Month YYYY (YYYY-MM)')` options starting from current month."""
    today = date.today()
    months: list[tuple[str, str]] = []
    year, month = today.year, today.month
    for _ in range(count):
        first_day = date(year, month, 1)
        ym = first_day.strftime("%Y-%m")
        months.append((ym, f"{first_day.strftime('%B %Y')} ({ym})"))
        month += 1
        if month > 12:
            month = 1
            year += 1
    return months

def generate_travel_prompt(
    use_flight: bool,
    use_hotel: bool,
    flight_inputs: dict[str, Any] | None = None,
    hotel_inputs: dict[str, Any] | None = None,
) -> str:
    """Generate a natural-language travel prompt dynamically from actual user inputs."""
    parts: list[str] = []

    if use_flight and flight_inputs:
        orig_code = flight_inputs.get("from_airport", "CAI")
        dest_code = flight_inputs.get("to_airport", "LHR")
        orig_city = (
            AIRPORTS_BY_CODE[orig_code].city if orig_code in AIRPORTS_BY_CODE else orig_code
        )
        dest_city = (
            AIRPORTS_BY_CODE[dest_code].city if dest_code in AIRPORTS_BY_CODE else dest_code
        )
        trip_type = flight_inputs.get("trip_type", "One-way")
        adults = flight_inputs.get("adults", 1)
        travel_class = flight_inputs.get("travel_class", "Economy")
        currency = flight_inputs.get("currency", "USD")
        direct_note = " Direct flights only." if flight_inputs.get("direct_only") else ""

        if trip_type == "Round-trip":
            dep = flight_inputs.get("departure_date", "")
            ret = flight_inputs.get("return_date", "")
            parts.append(
                f"Find round-trip flights from {orig_city} ({orig_code}) to {dest_city} ({dest_code}) "
                f"departing {dep} and returning {ret} for {adults} adult(s) in {travel_class} class "
                f"in {currency}.{direct_note}"
            )
        elif trip_type == "Cheapest dates":
            month = flight_inputs.get("month", "")
            parts.append(
                f"Find the cheapest flight dates from {orig_city} ({orig_code}) to {dest_city} ({dest_code}) "
                f"during {month} for {adults} adult(s) in {currency}."
            )
        else:
            dep = flight_inputs.get("departure_date", "")
            parts.append(
                f"Find one-way flights from {orig_city} ({orig_code}) to {dest_city} ({dest_code}) "
                f"on {dep} for {adults} adult(s) in {travel_class} class in {currency}.{direct_note}"
            )

    if use_hotel and hotel_inputs:
        city = hotel_inputs.get("city_name", "London")
        checkin = hotel_inputs.get("checkin", "")
        checkout = hotel_inputs.get("checkout", "")
        adults = hotel_inputs.get("adults", 2)
        rooms = hotel_inputs.get("rooms", 1)
        children_ages = hotel_inputs.get("children_ages") or []
        currency = hotel_inputs.get("currency", "USD")
        nationality = hotel_inputs.get("guest_nationality", "US")
        budget = hotel_inputs.get("max_budget")

        children_part = (
            f" and {len(children_ages)} child(ren) (children ages: {', '.join(str(a) for a in children_ages)})"
            if children_ages
            else ""
        )
        budget_part = f" under {currency} {int(budget)}" if budget and budget > 0 else ""
        refund_part = " with refundable rates only" if hotel_inputs.get("refundable_only") else ""

        prefix = "Also find" if parts else "Find"
        parts.append(
            f"{prefix} hotels in {city} from {checkin} to {checkout} for {adults} adult(s){children_part} "
            f"in {rooms} room(s) in {currency} (guest nationality: {nationality}){budget_part}{refund_part}."
        )

    return " ".join(parts) if parts else ""

def format_call_args(args: dict[str, Any]) -> str:
    """Format tool call arguments concisely for the activity log."""
    if not args:
        return "No arguments"
    return ", ".join(f"{key}={value}" for key, value in args.items())

def record_activity(
    name: str,
    args: dict[str, Any],
    status: str,
    correlation_id: str | None = None,
) -> None:
    """Record an agent or tool call in session state."""
    st.session_state.search_activity.append(
        {
            "name": name,
            "args": args,
            "status": status,
            "correlation_id": correlation_id,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }
    )

def send_chat_through_supervisor(user_text: str) -> str:
    """Send every chatbot message through the LangGraph Travel Supervisor."""
    cleaned = user_text.strip()
    if not cleaned:
        return ""

    st.session_state.chat_messages.append({"role": "user", "content": cleaned})
    thread_id = st.session_state.chat_thread_id

    try:
        with st.spinner("Travel Supervisor is coordinating your request..."):
            reply = ask_supervisor(cleaned, thread_id=thread_id)
    except Exception as error:
        logger.exception("Travel Supervisor chat failed thread_id=%s", thread_id)
        reply = (
            "The Travel Supervisor could not complete that request right now "
            f"({type(error).__name__}). Make sure Ollama is running locally and try again."
        )
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        record_activity(
            "TravelSupervisor",
            {"thread_id": thread_id, "error": type(error).__name__},
            "Error",
        )
        return reply

    reply = reply or "I couldn't generate a response. Please try again."
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
    record_activity(
        "TravelSupervisor",
        {"thread_id": thread_id},
        "Executed",
    )
    return reply

# =====================================================
# FLIGHT & HOTEL RESULT RENDERERS
# =====================================================
def format_duration_seconds(seconds: Any) -> str:
    """Format duration in seconds into a readable 'Xh Ym' string."""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds <= 0:
        return "N/A"
    total_minutes = int(round(seconds / 60))
    hours, minutes = divmod(total_minutes, 60)
    if hours and minutes:
        return f"{hours} hr {minutes} min"
    if hours:
        return f"{hours} hr"
    return f"{minutes} min"

def format_stops(stops: Any) -> str:
    """Format stop count into a readable label."""
    if not isinstance(stops, (int, float)) or isinstance(stops, bool):
        return "Stops N/A"
    count = int(stops)
    if count == 0:
        return "Direct"
    if count == 1:
        return "1 stop"
    return f"{count} stops"

def extract_flight_summary(
    flight: dict[str, Any],
    is_roundtrip: bool,
    default_currency: str = "",
) -> dict[str, Any]:
    """Normalize one-way and round-trip API flight records for UI rendering."""
    currency = extract_currency_from_flight(flight, default_currency=default_currency)
    num = flight.get("total_price_as_number") if is_roundtrip else flight.get("price_as_number")
    raw_price = flight.get("total_price") if is_roundtrip else flight.get("price")
    if currency and num is not None:
        price_display = f"{currency} {num}"
    elif raw_price and currency:
        price_display = f"{currency} ({raw_price})"
    elif raw_price:
        price_display = str(raw_price)
    elif num is not None:
        price_display = str(num)
    else:
        price_display = "N/A"

    if is_roundtrip:
        outbound_airline = flight.get("departure_flight_airline") or "Unknown airline"
        return_airline = flight.get("return_flight_airline") or outbound_airline
        airline_display = (
            outbound_airline
            if return_airline == outbound_airline
            else f"{outbound_airline} / {return_airline}"
        )
        duration_display = format_duration_seconds(flight.get("total_duration_seconds"))
        stops_value = flight.get("total_stops")
    else:
        outbound_airline = flight.get("airline") or "Unknown airline"
        return_airline = None
        airline_display = outbound_airline
        duration_display = flight.get("duration") or format_duration_seconds(
            flight.get("duration_seconds")
        )
        stops_value = flight.get("stops")

    return {
        "airline": str(airline_display),
        "outbound_airline": str(outbound_airline),
        "return_airline": str(return_airline) if return_airline else None,
        "from_airport": str(flight.get("from_airport") or "N/A"),
        "to_airport": str(flight.get("to_airport") or "N/A"),
        "price": str(price_display),
        "currency": currency,
        "duration": str(duration_display),
        "stops_label": format_stops(stops_value),
        "is_direct": stops_value == 0,
        "outbound_depart": str(
            flight.get("departure_flight_departure_description")
            or flight.get("departure_description")
            or "N/A"
        ),
        "outbound_arrive": str(
            flight.get("departure_flight_arrival_description")
            or flight.get("arrival_description")
            or "N/A"
        ),
        "outbound_duration": str(
            flight.get("departure_flight_duration")
            or flight.get("duration")
            or "N/A"
        ),
        "outbound_stops": format_stops(
            flight.get("departure_flight_stops")
            if is_roundtrip
            else flight.get("stops")
        ),
        "return_depart": str(flight.get("return_flight_departure_description") or ""),
        "return_arrive": str(flight.get("return_flight_arrival_description") or ""),
        "return_duration": str(flight.get("return_flight_duration") or ""),
        "return_stops": (
            format_stops(flight.get("return_flight_stops"))
            if is_roundtrip and flight.get("return_flight_stops") is not None
            else ""
        ),
        "buy_link": extract_booking_url(flight) or "",
    }

def render_highlight_card(
    title: str,
    badge_class: str,
    flight: dict[str, Any],
    is_roundtrip: bool,
    default_currency: str = "",
) -> None:
    """Render a Cheapest or Shortest flight highlight card."""
    info = extract_flight_summary(flight, is_roundtrip, default_currency=default_currency)
    link_html = (
        f'<a class="book-link-inline" href="{html.escape(info["buy_link"], quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">View / Book Flight ↗</a>'
        if is_valid_http_url(info["buy_link"])
        else '<span class="muted-note">Booking link unavailable</span>'
    )

    render_html(f"""
    <div class="highlight-card">
        <div class="highlight-top">
            <span class="highlight-badge {badge_class}">{html.escape(title)}</span>
            <span class="highlight-price">{html.escape(info["price"])}</span>
        </div>
        <div class="highlight-airline">{html.escape(info["airline"])}</div>
        <div class="highlight-meta">
            {html.escape(info["from_airport"])} → {html.escape(info["to_airport"])}
            &nbsp;·&nbsp; {html.escape(info["duration"])}
            &nbsp;·&nbsp; {html.escape(info["stops_label"])}
        </div>
        <div class="highlight-footer">{link_html}</div>
    </div>
    """)

def render_flight_card(
    flight: dict[str, Any],
    is_roundtrip: bool,
    is_cheapest: bool = False,
    is_shortest: bool = False,
    default_currency: str = "",
) -> None:
    """Render a detailed flight option card with verified details and booking link."""
    info = extract_flight_summary(flight, is_roundtrip, default_currency=default_currency)

    tags: list[str] = []
    if is_cheapest:
        tags.append('<span class="flight-tag tag-cheapest">Cheapest</span>')
    if is_shortest:
        tags.append('<span class="flight-tag tag-shortest">Shortest</span>')
    if info["is_direct"]:
        tags.append('<span class="flight-tag tag-direct">Direct</span>')
    else:
        tags.append(f'<span class="flight-tag tag-stops">{html.escape(info["stops_label"])}</span>')

    return_leg_html = ""
    if is_roundtrip and (info["return_depart"] or info["return_arrive"]):
        ret_airline = info["return_airline"] or info["outbound_airline"]
        ret_meta = " · ".join(p for p in (info["return_duration"], info["return_stops"]) if p)
        return_leg_html = f"""
        <div class="leg-row">
            <div class="leg-label">RETURN · {html.escape(ret_airline)}</div>
            <div class="leg-details">
                <span><strong>Depart:</strong> {html.escape(info["return_depart"] or "N/A")}</span>
                <span><strong>Arrive:</strong> {html.escape(info["return_arrive"] or "N/A")}</span>
                <span><strong>Duration:</strong> {html.escape(ret_meta or "N/A")}</span>
            </div>
        </div>
        """

    out_meta = " · ".join(p for p in (info["outbound_duration"], info["outbound_stops"]) if p)
    action_html = (
        f'<a class="book-btn" href="{html.escape(info["buy_link"], quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">View / Book Flight ↗</a>'
        if is_valid_http_url(info["buy_link"])
        else '<span class="muted-note">Booking link unavailable</span>'
    )

    render_html(f"""
    <div class="flight-card">
        <div class="flight-card-header">
            <div>
                <div class="flight-airline">{html.escape(info["airline"])}</div>
                <div class="flight-route">
                    {html.escape(info["from_airport"])} → {html.escape(info["to_airport"])}
                    &nbsp;·&nbsp; Total duration: {html.escape(info["duration"])}
                </div>
                <div class="flight-tags">{"".join(tags)}</div>
            </div>
            <div class="flight-price-col">
                <div class="flight-price">{html.escape(info["price"])}</div>
                {action_html}
            </div>
        </div>
        <div class="legs-container">
            <div class="leg-row">
                <div class="leg-label">OUTBOUND · {html.escape(info["outbound_airline"])}</div>
                <div class="leg-details">
                    <span><strong>Depart:</strong> {html.escape(info["outbound_depart"])}</span>
                    <span><strong>Arrive:</strong> {html.escape(info["outbound_arrive"])}</span>
                    <span><strong>Duration:</strong> {html.escape(out_meta or "N/A")}</span>
                </div>
            </div>
            {return_leg_html}
        </div>
    </div>
    """)

def render_hotel_card(hotel: dict[str, Any], is_cheapest: bool = False) -> None:
    """Render a Nuitée hotel result card with full stay total, tax breakdown, and honest link status."""
    tags: list[str] = []
    if is_cheapest:
        tags.append('<span class="flight-tag tag-cheapest">Lowest Returned Offer</span>')
    if hotel.get("refundable"):
        tags.append('<span class="flight-tag tag-shortest">Refundable</span>')
    else:
        tags.append('<span class="flight-tag tag-stops">Non-refundable</span>')
    if hotel.get("stars"):
        tags.append(f'<span class="flight-tag tag-direct">{int(hotel["stars"])}★</span>')

    offers_count = hotel.get("offers_compared_count") or len(hotel.get("offers") or []) or 1
    tags.append(f'<span class="flight-tag tag-stops">{offers_count} Nuitée offer(s) compared</span>')

    rating = hotel.get("rating")
    reviews = hotel.get("review_count")
    rating_line = f"Rating: {rating}/10" if rating is not None else "Unrated"
    if reviews:
        rating_line += f" ({reviews} reviews)"

    address = hotel.get("address") or ""
    city = hotel.get("city_name") or ""
    location_str = ", ".join(p for p in (address, city) if p)

    cancel_note = (
        f" · Free cancellation until {hotel['free_cancellation_until']}"
        if hotel.get("free_cancellation_until")
        else ""
    )

    currency = str(hotel.get("currency", "USD"))
    total_stay = hotel.get("total_price", hotel.get("best_price", 0))
    nights = hotel.get("nights")
    stay_label = f"Total for {nights} night(s)" if nights else "Total stay price"

    base_price = hotel.get("base_price")
    inc_taxes = hotel.get("included_taxes_amount")
    exc_taxes = hotel.get("excluded_taxes_amount")
    quoted_total = hotel.get("quoted_total")
    display_base = base_price if base_price is not None else (quoted_total if exc_taxes else None)
    price_parts: list[str] = []
    if display_base is not None:
        price_parts.append(f"Base: {currency} {display_base:.2f}")
    if inc_taxes is not None:
        price_parts.append(f"Included taxes/fees: {currency} {inc_taxes:.2f}")
    elif hotel.get("taxes_included") is True:
        price_parts.append("Taxes/fees included")
    if exc_taxes:
        price_parts.append(f"Due at property: {currency} {exc_taxes:.2f}")
    breakdown_line = " · ".join(price_parts) if price_parts else "Full tax breakdown not itemized by provider"

    booking_url = hotel.get("booking_url")
    booking_html = (
        f'<a class="book-btn" href="{html.escape(booking_url, quote=True)}" '
        'target="_blank" rel="noopener noreferrer">View / Book Hotel ↗</a>'
        if is_valid_http_url(booking_url)
        else '<span class="muted-note">Booking link unavailable (Nuitée API omits consumer URLs)</span>'
    )

    photo_html = ""
    if is_valid_http_url(hotel.get("photo_url")):
        photo_html = (
            f'<img src="{html.escape(hotel["photo_url"], quote=True)}" '
            'alt="Hotel photo" class="hotel-thumb" />'
        )

    render_html(f"""
    <div class="flight-card">
        <div class="flight-card-header">
            <div class="hotel-head-left">
                {photo_html}
                <div>
                    <div class="flight-airline">{html.escape(str(hotel.get("name", "Hotel")))}</div>
                    <div class="flight-route">{html.escape(location_str or "Location available")} · {html.escape(rating_line)}</div>
                    <div class="flight-tags">{"".join(tags)}</div>
                </div>
            </div>
            <div class="flight-price-col">
                <div class="flight-price">{html.escape(currency)} {total_stay:.2f}</div>
                <span class="muted-note">{html.escape(stay_label)}</span>
                {booking_html}
            </div>
        </div>
        <div class="legs-container">
            <div class="leg-row">
                <div class="leg-label">ROOM, BOARD & PRICE BREAKDOWN</div>
                <div class="leg-details">
                    <span><strong>Room:</strong> {html.escape(str(hotel.get("room_name", "Room")))}</span>
                    <span><strong>Meal:</strong> {html.escape(str(hotel.get("board_name", "Room Only")))}</span>
                    <span><strong>Policy:</strong> {html.escape(str(hotel.get("refundable_tag", "N/A")))}{html.escape(cancel_note)}</span>
                    <span><strong>Taxes:</strong> {html.escape(breakdown_line)}</span>
                </div>
            </div>
        </div>
    </div>
    """)

# =====================================================
# CUSTOM CSS
# =====================================================
CUSTOM_CSS = """
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #0b1120;
    --surface: #121b2f;
    --surface-2: #18243d;
    --surface-input: #0e1627;
    --border: #263550;
    --border-strong: #374a6d;
    --text: #f8fafc;
    --text-body: #e2e8f0;
    --muted: #9fb0c7;
    --subtle: #7f91aa;
    --accent: #8b5cf6;
    --accent-hover: #7c3aed;
    --accent-soft: rgba(139, 92, 246, 0.14);
    --cyan: #38bdf8;
    --success: #34d399;
    --warning: #fbbf24;
}

.stApp {
    background-color: var(--bg);
    background-image: radial-gradient(ellipse 80% 40% at 50% -10%, rgba(139, 92, 246, 0.14), transparent 70%);
    color: var(--text);
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 1160px;
    padding-top: 1.75rem;
    padding-bottom: 3.5rem;
}

#MainMenu,
footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

p, .stMarkdown p {
    color: var(--text-body);
    line-height: 1.65;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.4px;
}

.brand-logo {
    width: 42px;
    height: 42px;
    display: flex;
    justify-content: center;
    align-items: center;
    border-radius: 12px;
    font-size: 20px;
    background: var(--accent);
    color: #ffffff;
}

.brand-accent {
    color: #a78bfa;
}

.status-wrap {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 8px;
    padding-top: 4px;
    flex-wrap: wrap;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

.status-online {
    border: 1px solid rgba(52, 211, 153, 0.35);
    background: rgba(52, 211, 153, 0.12);
    color: #6ee7b7;
}

.status-warn {
    border: 1px solid rgba(251, 191, 36, 0.35);
    background: rgba(251, 191, 36, 0.12);
    color: #fde68a;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--success);
}

.status-dot-warn {
    background: var(--warning);
}

.hero {
    padding: 28px 0 18px;
}

.eyebrow {
    color: #a78bfa;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    margin-top: 10px;
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px, 4.2vw, 46px);
    font-weight: 700;
    line-height: 1.14;
    letter-spacing: -1.3px;
}

.hero-accent {
    color: #a78bfa;
}

.hero-subtitle {
    max-width: 680px;
    margin-top: 10px;
    color: var(--muted);
    font-size: 15px;
    line-height: 1.7;
}

.section-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 700;
}

.section-subtitle {
    margin-top: 4px;
    margin-bottom: 14px;
    color: var(--muted);
    font-size: 13.5px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
}

.card-heading {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 4px;
}

.card-icon {
    width: 34px;
    height: 34px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    background: var(--accent-soft);
    font-size: 16px;
    flex-shrink: 0;
}

.card-heading-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
}

.card-description {
    margin-left: 46px;
    margin-bottom: 12px;
    color: var(--muted);
    font-size: 12.5px;
}

.agent-card {
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: border-color 0.18s ease, background-color 0.18s ease;
}

.agent-card-active {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.16), rgba(18, 27, 47, 0.96));
    border: 1px solid rgba(139, 92, 246, 0.72);
    box-shadow: 0 0 0 1px rgba(139, 92, 246, 0.22);
}

.agent-card-inactive {
    background: var(--surface-input);
    border: 1px solid var(--border);
}

.agent-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
}

.agent-card-title-row {
    display: flex;
    align-items: center;
    gap: 10px;
}

.agent-card-icon {
    width: 34px;
    height: 34px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    font-size: 16px;
    background: var(--surface-2);
    border: 1px solid var(--border);
}

.agent-card-active .agent-card-icon {
    background: var(--accent-soft);
    border-color: rgba(139, 92, 246, 0.45);
}

.agent-card-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 15.5px;
    font-weight: 700;
}

.agent-card-desc {
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 8px;
    line-height: 1.45;
}

.agent-status-pill {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
}

.agent-status-on {
    background: rgba(139, 92, 246, 0.22);
    border: 1px solid rgba(167, 139, 250, 0.55);
    color: #ddd6fe;
}

.agent-status-off {
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: var(--subtle);
}

.search-route-hint {
    color: var(--muted);
    font-size: 12.5px;
    padding: 10px 14px;
    border-radius: 10px;
    background: var(--surface-input);
    border: 1px solid var(--border);
}

.prompt-sync-note {
    color: #c4b5fd;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 6px;
}

.prompt-custom-note {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 6px;
}

.stApp label {
    color: #dbe5f3 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.4px;
}

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTextArea textarea {
    background: var(--surface-input) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

.stTextInput input:focus,
.stNumberInput input:focus,
.stDateInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.22) !important;
    outline: none !important;
}

.stTextArea textarea {
    font-size: 14px !important;
    line-height: 1.6 !important;
    padding: 12px 14px !important;
}

div[data-baseweb="select"] > div {
    background: var(--surface-input) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    min-height: 44px;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-baseweb="select"]:focus-within > div {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.22) !important;
}

div[data-baseweb="select"] * {
    color: var(--text) !important;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border-strong) !important;
}

div[role="option"] {
    background: var(--surface-2) !important;
    color: var(--text) !important;
}

div[role="option"]:hover,
div[role="option"][aria-selected="true"] {
    background: #273756 !important;
}

.stButton button,
.stFormSubmitButton button {
    min-height: 44px;
    border-radius: 10px;
    font-weight: 600;
    transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

.stButton button[kind="primary"],
.stButton button[data-testid="stBaseButton-primary"],
.stFormSubmitButton button {
    border: 1px solid rgba(139, 92, 246, 0.65) !important;
    background: var(--accent) !important;
    color: #ffffff !important;
}

.stButton button[kind="primary"]:hover:not(:disabled),
.stButton button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
.stFormSubmitButton button:hover:not(:disabled) {
    background: var(--accent-hover) !important;
    border-color: #a78bfa !important;
    box-shadow: 0 4px 14px rgba(124, 58, 237, 0.35);
}

.stButton button[kind="secondary"],
.stButton button[data-testid="stBaseButton-secondary"] {
    border: 1px solid var(--border-strong) !important;
    background: var(--surface-2) !important;
    color: var(--text-body) !important;
}

.stButton button[kind="secondary"]:hover:not(:disabled),
.stButton button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
    border-color: rgba(139, 92, 246, 0.7) !important;
    background: #1f2e4d !important;
    color: #ffffff !important;
}

.stButton button:focus-visible,
.stFormSubmitButton button:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.35) !important;
}

.stButton button:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
}

div[data-testid="stChatMessage"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    margin-bottom: 10px;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.14), rgba(18, 27, 47, 0.96)) !important;
    border-color: rgba(139, 92, 246, 0.42) !important;
    border-left: 3px solid var(--accent) !important;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: var(--surface) !important;
    border-left: 3px solid #38bdf8 !important;
}

.summary-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    padding: 16px 20px;
    border-radius: 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    margin-bottom: 16px;
}

.summary-route {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: var(--text);
}

.summary-sub {
    color: var(--muted);
    font-size: 13px;
    margin-top: 2px;
}

.summary-stats {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.stat-chip {
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text-body);
    font-size: 12px;
    font-weight: 600;
}

.highlight-card,
.flight-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}

.highlight-top,
.flight-card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
    flex-wrap: wrap;
}

.hotel-head-left {
    display: flex;
    gap: 14px;
    align-items: flex-start;
}

.hotel-thumb {
    width: 84px;
    height: 68px;
    object-fit: cover;
    border-radius: 10px;
    border: 1px solid var(--border);
    flex-shrink: 0;
}

.highlight-badge,
.flight-tag {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
}

.badge-cheapest,
.tag-cheapest {
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
}

.badge-shortest,
.tag-shortest {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #7dd3fc;
}

.tag-direct {
    background: rgba(139, 92, 246, 0.16);
    border: 1px solid rgba(139, 92, 246, 0.38);
    color: #c4b5fd;
}

.tag-stops {
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}

.highlight-price,
.flight-price {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 22px;
    font-weight: 700;
    color: var(--text);
}

.highlight-airline,
.flight-airline {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: var(--text);
}

.highlight-meta,
.flight-route {
    margin-top: 4px;
    color: var(--muted);
    font-size: 13px;
}

.flight-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 8px;
}

.flight-price-col {
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 8px;
}

.book-btn {
    display: inline-block;
    padding: 8px 14px;
    border-radius: 9px;
    background: var(--accent);
    color: #ffffff !important;
    font-size: 12.5px;
    font-weight: 600;
    text-decoration: none !important;
}

.book-link-inline {
    color: var(--cyan) !important;
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
}

.legs-container {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.leg-row {
    background: var(--surface-input);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
}

.leg-label {
    color: #a78bfa;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    margin-bottom: 4px;
}

.leg-details {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    color: var(--text-body);
    font-size: 13px;
}

.muted-note {
    color: var(--muted);
    font-size: 12px;
}

.disclaimer-box {
    margin-top: 12px;
    padding: 12px 16px;
    border-radius: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 12.5px;
}

.dates-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: var(--surface);
}

.dates-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
}

.dates-table th {
    text-align: left;
    padding: 12px 16px;
    background: var(--surface-2);
    color: var(--text);
    border-bottom: 1px solid var(--border);
}

.dates-table td {
    padding: 11px 16px;
    color: var(--text-body);
    border-bottom: 1px solid var(--border);
}

.activity-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    margin-bottom: 8px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface-input);
    flex-wrap: wrap;
}

.activity-name { color: var(--text); font-weight: 600; font-size: 13px; }
.activity-args { color: var(--muted); font-size: 12px; font-family: monospace; }
.activity-meta { color: #6ee7b7; font-size: 11.5px; font-weight: 600; }
.activity-meta-err { color: #fca5a5; font-size: 11.5px; font-weight: 600; }

.ecosystem-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

.ecosystem-active {
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
}

.ecosystem-soon {
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}

hr { border-color: var(--border) !important; margin: 22px 0 !important; }

@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        padding-bottom: 2.5rem;
    }

    .status-wrap {
        justify-content: flex-start;
        padding-top: 8px;
    }

    .hero {
        padding: 18px 0 12px;
    }

    .card-description {
        margin-left: 0;
    }

    .flight-price-col {
        text-align: left;
        align-items: flex-start;
        width: 100%;
    }

    .book-btn {
        width: 100%;
        text-align: center;
    }

    .summary-bar {
        padding: 14px;
    }
}

</style>
"""

def main() -> None:
    """Render the Voyage AI Streamlit application."""
    st.set_page_config(
        page_title="Voyage AI | Multi-Agent Travel Planner",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # =====================================================
    # HEADER
    # =====================================================
    header_left, header_right = st.columns([2, 2])

    with header_left:
        render_html("""
        <div class="brand">
            <div class="brand-logo">✈</div>
            <div>VOYAGE <span class="brand-accent">AI</span></div>
        </div>
        """)

    with header_right:
        flight_badge = (
            '<span class="status-pill status-online"><span class="status-dot"></span>FLIGHT API READY</span>'
            if get_rapidapi_key()
            else '<span class="status-pill status-warn"><span class="status-dot status-dot-warn"></span>FLIGHT KEY MISSING</span>'
        )
        hotel_badge = (
            '<span class="status-pill status-online"><span class="status-dot"></span>HOTEL API READY</span>'
            if get_nuitee_api_key()
            else '<span class="status-pill status-warn"><span class="status-dot status-dot-warn"></span>HOTEL KEY MISSING</span>'
        )
        render_html(f'<div class="status-wrap">{flight_badge}{hotel_badge}</div>')


    # =====================================================
    # HERO
    # =====================================================
    render_html("""
    <div class="hero">
        <div class="eyebrow">MULTI-AGENT TRAVEL INTELLIGENCE</div>
        <div class="hero-title">
            Your journey.<br>
            <span class="hero-accent">Intelligently planned.</span>
        </div>
        <div class="hero-subtitle">
            Select Flight Agent, Hotel Agent, or both. Search immediately with Search Now, or refine the
            auto-generated prompt inside the Travel Supervisor chat below.
        </div>
    </div>
    """)

    # =====================================================
    # 01 / AGENT SELECTION & TRIP INPUTS
    # =====================================================
    render_html("""
    <div class="section-title">01 / Select agents & configure trip</div>
    <div class="section-subtitle">
        Choose one or both travel agents to display their search inputs.
    </div>
    """)

    with st.container(border=True):
        use_flight = bool(st.session_state.select_flight_agent)
        use_hotel = bool(st.session_state.select_hotel_agent)

        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            flight_card_cls = "agent-card agent-card-active" if use_flight else "agent-card agent-card-inactive"
            flight_pill_cls = "agent-status-pill agent-status-on" if use_flight else "agent-status-pill agent-status-off"
            flight_pill_txt = "● Selected" if use_flight else "○ Off"
            render_html(f"""
            <div class="{flight_card_cls}">
                <div class="agent-card-top">
                    <div class="agent-card-title-row">
                        <div class="agent-card-icon">✈️</div>
                        <div class="agent-card-title">Flight Agent</div>
                    </div>
                    <span class="{flight_pill_cls}">{flight_pill_txt}</span>
                </div>
                <div class="agent-card-desc">
                    Live one-way, round-trip, and cheapest-date quotes via Google Flights API.
                </div>
            </div>
            """)
            st.button(
                "✓ Flight Agent Selected" if use_flight else "+ Select Flight Agent",
                key="toggle_flight_agent",
                type="primary" if use_flight else "secondary",
                on_click=_toggle_agent,
                args=("select_flight_agent",),
                width="stretch",
            )

        with sel_col2:
            hotel_card_cls = "agent-card agent-card-active" if use_hotel else "agent-card agent-card-inactive"
            hotel_pill_cls = "agent-status-pill agent-status-on" if use_hotel else "agent-status-pill agent-status-off"
            hotel_pill_txt = "● Selected" if use_hotel else "○ Off"
            render_html(f"""
            <div class="{hotel_card_cls}">
                <div class="agent-card-top">
                    <div class="agent-card-title-row">
                        <div class="agent-card-icon">🏨</div>
                        <div class="agent-card-title">Hotel Agent</div>
                    </div>
                    <span class="{hotel_pill_cls}">{hotel_pill_txt}</span>
                </div>
                <div class="agent-card-desc">
                    Real-time hotel availability, rooms, meal plans, and cancellation policies via Nuitée.
                </div>
            </div>
            """)
            st.button(
                "✓ Hotel Agent Selected" if use_hotel else "+ Select Hotel Agent",
                key="toggle_hotel_agent",
                type="primary" if use_hotel else "secondary",
                on_click=_toggle_agent,
                args=("select_hotel_agent",),
                width="stretch",
            )

        if not use_flight and not use_hotel:
            st.info(
                "No search agents selected. Select **Flight Agent** or **Hotel Agent** above to configure trip fields, "
                "or type any travel question directly into the Travel Supervisor chat below."
            )

        today = date.today()
        flight_inputs: dict[str, Any] = {}
        hotel_inputs: dict[str, Any] = {}

        if use_flight:
            st.markdown("---")
            render_html("""
            <div class="card-heading">
                <div class="card-icon">✈️</div>
                <div class="card-heading-title">Flight Agent Inputs</div>
            </div>
            <div class="card-description">
                Configure route, dates, passengers, travel class, and optional direct-flight preference.
            </div>
            """)

            trip_type = st.radio(
                "TRIP TYPE",
                options=TRIP_TYPES,
                horizontal=True,
                key="flight_trip_type",
            )

            default_from_idx = AIRPORT_CODES.index("CAI") if "CAI" in AIRPORT_CODES else 0
            default_to_idx = AIRPORT_CODES.index("LHR") if "LHR" in AIRPORT_CODES else 1

            f_col1, f_col2 = st.columns(2)
            with f_col1:
                origin_code = st.selectbox(
                    "ORIGIN AIRPORT",
                    options=AIRPORT_CODES,
                    index=default_from_idx,
                    format_func=format_airport_option,
                    key="flight_origin",
                )
            with f_col2:
                destination_code = st.selectbox(
                    "DESTINATION AIRPORT",
                    options=AIRPORT_CODES,
                    index=default_to_idx,
                    format_func=format_airport_option,
                    key="flight_destination",
                )

            departure_date_val: date | None = None
            return_date_val: date | None = None
            target_month_val: str | None = None

            if trip_type == "One-way":
                d_col1, d_col2, d_col3 = st.columns(3)
                with d_col1:
                    departure_date_val = st.date_input(
                        "DEPARTURE DATE",
                        value=today + timedelta(days=30),
                        min_value=today,
                        key="flight_dep_oneway",
                    )
                with d_col2:
                    flight_adults = st.number_input(
                        "ADULTS",
                        min_value=1,
                        max_value=9,
                        value=1,
                        key="flight_adults_oneway",
                    )
                with d_col3:
                    flight_currency = st.selectbox(
                        "CURRENCY",
                        options=SUPPORTED_CURRENCIES,
                        key="flight_curr_oneway",
                    )
            elif trip_type == "Round-trip":
                d_col1, d_col2, d_col3, d_col4 = st.columns(4)
                with d_col1:
                    departure_date_val = st.date_input(
                        "DEPARTURE DATE",
                        value=today + timedelta(days=30),
                        min_value=today,
                        key="flight_dep_rt",
                    )
                with d_col2:
                    return_date_val = st.date_input(
                        "RETURN DATE (OPTIONAL FOR ONE-WAY)",
                        value=today + timedelta(days=37),
                        min_value=today + timedelta(days=1),
                        key="flight_ret_rt",
                    )
                with d_col3:
                    flight_adults = st.number_input(
                        "ADULTS",
                        min_value=1,
                        max_value=9,
                        value=1,
                        key="flight_adults_rt",
                    )
                with d_col4:
                    flight_currency = st.selectbox(
                        "CURRENCY",
                        options=SUPPORTED_CURRENCIES,
                        key="flight_curr_rt",
                    )
            else:
                month_options = get_upcoming_months(count=12)
                month_values = [item[0] for item in month_options]
                month_labels = dict(month_options)
                d_col1, d_col2, d_col3 = st.columns(3)
                with d_col1:
                    target_month_val = st.selectbox(
                        "TRAVEL MONTH",
                        options=month_values,
                        index=min(1, len(month_values) - 1),
                        format_func=lambda ym: month_labels[ym],
                        key="flight_month",
                    )
                with d_col2:
                    flight_adults = st.number_input(
                        "ADULTS",
                        min_value=1,
                        max_value=9,
                        value=1,
                        key="flight_adults_cd",
                    )
                with d_col3:
                    flight_currency = st.selectbox(
                        "CURRENCY",
                        options=SUPPORTED_CURRENCIES,
                        key="flight_curr_cd",
                    )

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                travel_class = st.selectbox(
                    "TRAVEL CLASS",
                    options=TRAVEL_CLASSES,
                    key="flight_class",
                )
            with p_col2:
                st.markdown("<div style='height: 24px'></div>", unsafe_allow_html=True)
                direct_only = st.checkbox(
                    "Direct flights only (optional)",
                    value=False,
                    key="flight_direct_only",
                )

            flight_inputs = {
                "trip_type": trip_type,
                "from_airport": origin_code,
                "to_airport": destination_code,
                "departure_date": departure_date_val.isoformat() if departure_date_val else None,
                "return_date": return_date_val.isoformat() if return_date_val else None,
                "month": target_month_val,
                "adults": int(flight_adults),
                "travel_class": travel_class,
                "direct_only": bool(direct_only),
                "currency": flight_currency,
            }

        if use_hotel:
            st.markdown("---")
            render_html("""
            <div class="card-heading">
                <div class="card-icon">🏨</div>
                <div class="card-heading-title">Hotel Agent Inputs (Nuitée)</div>
            </div>
            <div class="card-description">
                Configure hotel destination, stay dates, room occupancy, nationality, and optional budget.
            </div>
            """)

            destinations = get_hotel_destinations()
            dest_labels = [d["label"] for d in destinations]
            default_city = "London"
            if use_flight and flight_inputs.get("to_airport") in AIRPORTS_BY_CODE:
                default_city = AIRPORTS_BY_CODE[flight_inputs["to_airport"]].city
            default_dest_idx = next(
                (i for i, d in enumerate(destinations) if d["city"] == default_city),
                0,
            )

            h_col1, h_col2, h_col3 = st.columns([2, 1, 1])
            with h_col1:
                selected_dest_label = st.selectbox(
                    "DESTINATION",
                    options=dest_labels,
                    index=default_dest_idx,
                    key="hotel_destination",
                )
                selected_dest = destinations[dest_labels.index(selected_dest_label)]
            with h_col2:
                default_checkin = (
                    date.fromisoformat(flight_inputs["departure_date"])
                    if use_flight and flight_inputs.get("departure_date")
                    else today + timedelta(days=30)
                )
                checkin_val = st.date_input(
                    "CHECK-IN DATE",
                    value=default_checkin,
                    min_value=today,
                    key="hotel_checkin",
                )
            with h_col3:
                default_checkout = (
                    date.fromisoformat(flight_inputs["return_date"])
                    if use_flight
                    and flight_inputs.get("return_date")
                    and flight_inputs["return_date"] > default_checkin.isoformat()
                    else default_checkin + timedelta(days=3)
                )
                checkout_val = st.date_input(
                    "CHECK-OUT DATE",
                    value=default_checkout,
                    min_value=today + timedelta(days=1),
                    key="hotel_checkout",
                )

            g_col1, g_col2, g_col3, g_col4 = st.columns(4)
            with g_col1:
                hotel_adults = st.number_input(
                    "ADULTS",
                    min_value=1,
                    max_value=9,
                    value=2,
                    key="hotel_adults",
                )
            with g_col2:
                hotel_children = st.number_input(
                    "CHILDREN",
                    min_value=0,
                    max_value=6,
                    value=0,
                    key="hotel_children",
                )
            with g_col3:
                hotel_rooms = st.number_input(
                    "ROOMS",
                    min_value=1,
                    max_value=5,
                    value=1,
                    key="hotel_rooms",
                )
            with g_col4:
                hotel_nationality = st.selectbox(
                    "GUEST NATIONALITY",
                    options=GUEST_NATIONALITIES,
                    index=0,
                    key="hotel_nationality",
                )

            children_ages: list[int] = []
            if int(hotel_children) > 0:
                age_cols = st.columns(int(hotel_children))
                for idx, age_col in enumerate(age_cols):
                    with age_col:
                        age = st.number_input(
                            f"CHILD {idx + 1} AGE",
                            min_value=0,
                            max_value=17,
                            value=8,
                            key=f"hotel_child_age_{idx}",
                        )
                        children_ages.append(int(age))

            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                hotel_budget = st.number_input(
                    "MAX BUDGET (OPTIONAL, 0 = NO LIMIT)",
                    min_value=0.0,
                    value=0.0,
                    step=50.0,
                    key="hotel_budget",
                )
            with b_col2:
                hotel_currency = st.selectbox(
                    "CURRENCY",
                    options=SUPPORTED_CURRENCIES,
                    key="hotel_currency",
                )
            with b_col3:
                st.markdown("<div style='height: 24px'></div>", unsafe_allow_html=True)
                hotel_refundable_only = st.checkbox(
                    "Refundable rates only (optional)",
                    value=False,
                    key="hotel_refundable_only",
                )

            hotel_inputs = {
                "city_name": selected_dest["city"],
                "country_code": selected_dest["country_code"],
                "checkin": checkin_val.isoformat(),
                "checkout": checkout_val.isoformat(),
                "adults": int(hotel_adults),
                "children_ages": children_ages,
                "rooms": int(hotel_rooms),
                "max_budget": float(hotel_budget) if hotel_budget > 0 else None,
                "currency": hotel_currency,
                "guest_nationality": hotel_nationality,
                "refundable_only": bool(hotel_refundable_only),
            }

        # -------------------------------------------------
        # DIRECT SEARCH NOW + SYNC GENERATED PROMPT TO CHAT
        # -------------------------------------------------
        auto_prompt = generate_travel_prompt(
            use_flight=use_flight,
            use_hotel=use_hotel,
            flight_inputs=flight_inputs,
            hotel_inputs=hotel_inputs,
        )

        if use_flight and use_hotel:
            route_hint = "Search Now routes via **Travel Supervisor** (Flight Agent + Hotel Agent)."
        elif use_flight:
            route_hint = "Search Now routes directly to **Flight Agent** (Google Flights API)."
        elif use_hotel:
            route_hint = "Search Now routes directly to **Hotel Agent** (Nuitée API)."
        else:
            route_hint = "Select **Flight Agent** or **Hotel Agent** above to enable direct search."

        st.markdown("---")
        sn_col1, sn_col2 = st.columns([2, 1])
        with sn_col1:
            st.markdown(f'<div class="search-route-hint">{route_hint.replace("**", "")}</div>', unsafe_allow_html=True)
        with sn_col2:
            search_now_clicked = st.button(
                "⚡  Search Now",
                type="primary",
                width="stretch",
                key="btn_search_now",
                disabled=not (use_flight or use_hotel),
            )

        if use_flight or use_hotel:

            if search_now_clicked:
                validation_errors: list[str] = []
                if use_flight:
                    if flight_inputs["from_airport"] == flight_inputs["to_airport"]:
                        validation_errors.append("Flight origin and destination airports must be different.")
                    if (
                        flight_inputs["trip_type"] == "Round-trip"
                        and flight_inputs.get("return_date")
                        and flight_inputs["return_date"] <= flight_inputs["departure_date"]
                    ):
                        validation_errors.append("Flight return date must be after departure date.")
                if use_hotel:
                    if hotel_inputs["checkout"] <= hotel_inputs["checkin"]:
                        validation_errors.append("Hotel check-out date must be after check-in date.")

                if validation_errors:
                    for err in validation_errors:
                        st.warning(err)
                else:
                    corr_id = uuid.uuid4().hex[:10]
                    try:
                        if use_flight and not use_hotel:
                            # Flight only -> FlightAgent directly
                            direct_flight_agent = _build_cached_flight_agent()
                            with st.spinner("Flight Agent is searching live flights..."):
                                f_res = direct_flight_agent.search(
                                    **flight_inputs,
                                    correlation_id=corr_id,
                                )
                            st.session_state.flight_search_result = f_res.get("raw") or {
                                "error": f_res.get("error")
                            }
                            st.session_state.flight_search_meta = _build_flight_meta(flight_inputs)
                            st.session_state.hotel_search_result = None
                            record_activity(
                                f"FlightAgent.{f_res['tool_called']}",
                                f_res["tool_args"],
                                "Executed" if f_res["success"] else "Error",
                                correlation_id=corr_id,
                            )

                        elif use_hotel and not use_flight:
                            # Hotel only -> HotelAgent directly
                            direct_hotel_agent = HotelAgent()
                            with st.spinner("Hotel Agent is searching Nuitée rates..."):
                                h_res = direct_hotel_agent.search(
                                    **hotel_inputs,
                                    session_id=st.session_state.chat_thread_id,
                                    correlation_id=corr_id,
                                )
                            st.session_state.hotel_search_result = (
                                h_res["data"]
                                if h_res["success"]
                                else (h_res.get("data") or {"error": h_res.get("error")})
                            )
                            st.session_state.hotel_search_meta = hotel_inputs
                            st.session_state.flight_search_result = None
                            record_activity(
                                f"HotelAgent.{h_res['tool_called']}",
                                h_res["tool_args"],
                                "Executed" if h_res["success"] else "Error",
                                correlation_id=corr_id,
                            )

                        else:
                            # Both selected -> run Flight & Hotel Agents directly
                            with st.spinner("Searching flights and hotels..."):
                                f_res = _build_cached_flight_agent().search(
                                    **flight_inputs,
                                    correlation_id=corr_id,
                                )
                                h_res = HotelAgent().search(
                                    **hotel_inputs,
                                    session_id=st.session_state.chat_thread_id,
                                    correlation_id=corr_id,
                                )
                            st.session_state.flight_search_result = f_res.get("raw") or (
                                {"error": f_res.get("error")} if f_res.get("error") else None
                            )
                            st.session_state.flight_search_meta = _build_flight_meta(flight_inputs)
                            st.session_state.hotel_search_result = (
                                h_res.get("data")
                                if h_res.get("success")
                                else (h_res.get("data") or {"error": h_res.get("error")})
                            )
                            st.session_state.hotel_search_meta = hotel_inputs
                            record_activity(
                                "SearchNow.FlightAndHotel",
                                {"agents": "flight, hotel"},
                                "Executed",
                                correlation_id=corr_id,
                            )

                    except Exception as error:
                        logger.exception("Search Now failed correlation_id=%s", corr_id)
                        st.error(f"Search failed ({type(error).__name__}): {error}")

    # =====================================================
    # 02 / DIRECT SEARCH RESULTS
    # =====================================================
    if st.session_state.flight_search_result is not None and st.session_state.flight_search_meta is not None:
        st.markdown("---")
        meta = st.session_state.flight_search_meta
        raw_result = st.session_state.flight_search_result
        result_trip_type = meta["trip_type"]

        render_html("""
        <div class="section-title">Flight results</div>
        <div class="section-subtitle">Live quotes returned from Google Flights API.</div>
        """)

        if isinstance(raw_result, dict) and raw_result.get("error"):
            if raw_result.get("status_code") == 429 or raw_result.get("error_code") == "RATE_LIMITED":
                st.warning(str(raw_result["error"]))
            else:
                st.error(str(raw_result["error"]))
            if raw_result.get("fallback_note"):
                st.caption(str(raw_result["fallback_note"]))

        elif result_trip_type == "Cheapest dates":
            normalized = normalize_cheapest_dates_results(raw_result, default_currency=meta["currency"])
            if normalized.get("error"):
                st.error(str(normalized["error"]))
            elif not normalized.get("dates"):
                st.info("No cheapest-date prices were returned for this route and month.")
            else:
                dates_list = normalized["dates"]
                cheapest_entry = normalized.get("cheapest")
                res_currency = normalized["currency"]
                has_return_dates = any(item.get("return_date") for item in dates_list)

                render_html(f"""
                <div class="summary-bar">
                    <div>
                        <div class="summary-route">{html.escape(meta["origin"])} → {html.escape(meta["destination"])}</div>
                        <div class="summary-sub">Cheapest dates · {html.escape(meta["schedule"])} · Currency: {html.escape(str(res_currency))}</div>
                    </div>
                    <div class="summary-stats">
                        <span class="stat-chip">Dates with prices: {len(dates_list)}</span>
                    </div>
                </div>
                """)

                if isinstance(cheapest_entry, dict):
                    dep_d = cheapest_entry.get("departure_date") or "N/A"
                    ret_d = cheapest_entry.get("return_date")
                    date_line = f"{dep_d} → {ret_d}" if ret_d else str(dep_d)
                    cheapest_url = cheapest_entry.get("buy_link")
                    cheapest_link_html = (
                        f'<a class="book-link-inline" href="{html.escape(cheapest_url, quote=True)}" target="_blank" rel="noopener noreferrer">View / Book Flight ↗</a>'
                        if is_valid_http_url(cheapest_url)
                        else '<span class="muted-note">Booking link unavailable (calendar fares are estimates — run One-way or Round-trip for live booking links)</span>'
                    )
                    render_html(f"""
                    <div class="highlight-card">
                        <div class="highlight-top">
                            <span class="highlight-badge badge-cheapest">Cheapest Date</span>
                            <span class="highlight-price">{html.escape(str(res_currency))} {html.escape(str(cheapest_entry.get("price", "N/A")))}</span>
                        </div>
                        <div class="highlight-airline">Best departure: {html.escape(date_line)}</div>
                        <div class="highlight-footer">{cheapest_link_html}</div>
                    </div>
                    """)

                return_header = "<th>Return Date</th>" if has_return_dates else ""
                rows_html: list[str] = []
                for entry in dates_list:
                    dep_val = html.escape(str(entry.get("departure_date") or "N/A"))
                    ret_cell = f"<td>{html.escape(str(entry.get('return_date') or '—'))}</td>" if has_return_dates else ""
                    price_val = html.escape(f"{res_currency} {entry.get('price')}")
                    entry_url = entry.get("buy_link")
                    booking_cell = (
                        f'<a class="book-link-inline" href="{html.escape(entry_url, quote=True)}" target="_blank" rel="noopener noreferrer">View / Book Flight ↗</a>'
                        if is_valid_http_url(entry_url)
                        else '<span class="muted-note">Booking link unavailable</span>'
                    )
                    rows_html.append(f"<tr><td>{dep_val}</td>{ret_cell}<td><strong>{price_val}</strong></td><td>{booking_cell}</td></tr>")

                render_html(
                    '<div class="dates-table-wrap"><table class="dates-table">'
                    f"<thead><tr><th>Departure Date</th>{return_header}<th>Estimated Price ({html.escape(str(res_currency))})</th><th>Booking</th></tr></thead>"
                    f"<tbody>{''.join(rows_html)}</tbody></table></div>"
                )
        else:
            is_roundtrip = result_trip_type == "Round-trip"
            ranked = rank_flight_results(
                raw_result,
                limit=None,
                direct_only=bool(meta.get("direct_only")),
            )
            if ranked.get("error"):
                st.info(f"No flight options matched: {ranked['error']}")
            else:
                options = ranked.get("top_options", [])
                cheapest_flight = ranked.get("cheapest_flight")
                shortest_flight = ranked.get("shortest_flight")
                direct_count = ranked.get("direct_flights_count", 0)

                render_html(f"""
                <div class="summary-bar">
                    <div>
                        <div class="summary-route">{html.escape(meta["origin"])} → {html.escape(meta["destination"])}</div>
                        <div class="summary-sub">{html.escape(result_trip_type)} · {html.escape(meta["schedule"])} · Currency: {html.escape(meta["currency"])}</div>
                    </div>
                    <div class="summary-stats">
                        <span class="stat-chip">{len(options)} unique options</span>
                        <span class="stat-chip">{direct_count} direct</span>
                    </div>
                </div>
                """)

                if cheapest_flight or shortest_flight:
                    hl_left, hl_right = st.columns(2)
                    with hl_left:
                        if cheapest_flight:
                            render_highlight_card(
                                "Cheapest Option",
                                "badge-cheapest",
                                cheapest_flight,
                                is_roundtrip,
                                default_currency=meta["currency"],
                            )
                    with hl_right:
                        if shortest_flight:
                            render_highlight_card(
                                "Shortest Option",
                                "badge-shortest",
                                shortest_flight,
                                is_roundtrip,
                                default_currency=meta["currency"],
                            )

                cheapest_link = (cheapest_flight or {}).get("buy_link")
                shortest_link = (shortest_flight or {}).get("buy_link")
                for flight in options:
                    f_link = flight.get("buy_link")
                    render_flight_card(
                        flight,
                        is_roundtrip=is_roundtrip,
                        is_cheapest=(flight is cheapest_flight or (bool(cheapest_link) and f_link == cheapest_link)),
                        is_shortest=(flight is shortest_flight or (bool(shortest_link) and f_link == shortest_link)),
                        default_currency=meta["currency"],
                    )

                render_html("""
                <div class="disclaimer-box">
                    Flight prices are live total quotes from Google Flights API; separate tax/fee breakdowns are not itemized by this endpoint. Confirm final fares and taxes on the booking link page.
                </div>
                """)

    if st.session_state.hotel_search_result is not None and st.session_state.hotel_search_meta is not None:
        st.markdown("---")
        h_meta = st.session_state.hotel_search_meta
        h_data = st.session_state.hotel_search_result

        render_html("""
        <div class="section-title">Hotel results (Nuitée)</div>
        <div class="section-subtitle">Live hotel availability, room rates, meal plans, and cancellation policies.</div>
        """)

        if isinstance(h_data, dict) and h_data.get("error"):
            st.error(str(h_data["error"]))
            if h_data.get("fallback_note"):
                st.caption(str(h_data["fallback_note"]))
        else:
            hotels = h_data.get("hotels") or []
            if not hotels:
                st.info("No hotel rates matched your selected destination, dates, or budget.")
                if h_data.get("fallback_note"):
                    st.caption(str(h_data["fallback_note"]))
            else:
                cheapest_h = h_data.get("cheapest_hotel")
                render_html(f"""
                <div class="summary-bar">
                    <div>
                        <div class="summary-route">Hotels in {html.escape(str(h_meta.get("city_name", "")))}</div>
                        <div class="summary-sub">{html.escape(str(h_meta.get("checkin", "")))} → {html.escape(str(h_meta.get("checkout", "")))} · Currency: {html.escape(str(h_meta.get("currency", "USD")))}</div>
                    </div>
                    <div class="summary-stats">
                        <span class="stat-chip">{len(hotels)} properties available</span>
                    </div>
                </div>
                """)
                for hotel in hotels:
                    render_hotel_card(hotel, is_cheapest=(hotel is cheapest_h))

                scope_note = html.escape(
                    str(
                        h_data.get("price_comparison_scope")
                        or "Sorted lowest to highest total stay price among returned Nuitée offers; external OTAs were not queried."
                    )
                )
                render_html(f"""
                <div class="disclaimer-box">
                    {scope_note} Nuitée LiteAPI does not return consumer booking URLs in search responses.
                </div>
                """)

    # =====================================================
    # 02 / UNIFIED TRAVEL SUPERVISOR CHATBOT (WITH PROMPT SYNC)
    # =====================================================
    if st.session_state.clear_chat_input_next_run:
        st.session_state.chat_input_text = ""
        st.session_state.chat_input_user_edited = False
        st.session_state.clear_chat_input_next_run = False

    if auto_prompt != st.session_state.last_auto_prompt:
        current_chat_text = st.session_state.get("chat_input_text", "").strip()
        prev_auto_text = st.session_state.get("last_auto_prompt", "").strip()
        can_auto_update = (not st.session_state.chat_input_user_edited) or (
            current_chat_text in ("", prev_auto_text)
        )
        if can_auto_update:
            st.session_state.chat_input_text = auto_prompt
            st.session_state.chat_input_user_edited = False
        st.session_state.last_auto_prompt = auto_prompt

    st.markdown("---")
    chat_head_left, chat_head_right = st.columns([3, 1])

    with chat_head_left:
        render_html("""
        <div class="section-title">02 / Travel Supervisor Chat</div>
        <div class="section-subtitle">
            Your trip selections automatically draft a prompt in the chat box below. Edit freely, send, or ask follow-ups.
        </div>
        """)

    with chat_head_right:
        if st.button(
            "＋ New conversation",
            type="secondary",
            width="stretch",
            key="btn_new_chat",
        ):
            st.session_state.chat_thread_id = uuid.uuid4().hex
            st.session_state.chat_messages = []
            st.session_state.chat_input_user_edited = False
            st.session_state.last_auto_prompt = ""
            st.rerun()

    if not st.session_state.chat_messages:
        with st.container(border=True):
            render_html("""
            <div style="text-align:center;padding:20px 16px">
                <div style="font-size:30px">🧭</div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:17px;font-weight:700;color:#f8fafc;margin-top:6px;">
                    Ask the Travel Supervisor
                </div>
                <div style="color:#9fb0c7;font-size:13px;margin-top:6px;">
                    Edit the pre-filled prompt below or type naturally — e.g. "Find flights from Cairo to London on 2027-02-01", then "Also find a hotel near the city center", then "Make it cheaper".
                </div>
            </div>
            """)
    else:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.container(border=True):
        has_synced_prompt = bool(auto_prompt) and (
            st.session_state.get("chat_input_text", "").strip() == auto_prompt.strip()
        )
        show_sync_btn = bool(auto_prompt) and not has_synced_prompt

        note_col, sync_col = st.columns([3, 1])
        with note_col:
            if has_synced_prompt:
                render_html('<div class="prompt-sync-note">✨ Prompt synced with selected trip inputs — edit freely or click Send</div>')
            elif st.session_state.get("chat_input_text", "").strip():
                render_html('<div class="prompt-custom-note">✏️ Custom message — manual edits are preserved when changing form inputs</div>')
            else:
                render_html('<div class="prompt-custom-note">💬 Type a message or follow-up question for the Travel Supervisor</div>')
        with sync_col:
            if show_sync_btn:
                st.button(
                    "↻ Sync form prompt",
                    type="secondary",
                    key="btn_sync_prompt",
                    on_click=_sync_prompt_to_chat,
                    width="stretch",
                )

        st.text_area(
            "CHAT MESSAGE",
            height=90,
            placeholder="Ask about flights, hotels, or follow-ups like 'Also find a hotel near the city center' or 'Make it cheaper'...",
            label_visibility="collapsed",
            key="chat_input_text",
            on_change=_on_chat_input_change,
        )

        send_col1, send_col2 = st.columns([3, 1])
        with send_col2:
            chat_submitted = st.button(
                "Send →",
                type="primary",
                width="stretch",
                key="btn_send_chat",
            )

    if chat_submitted:
        msg_to_send = st.session_state.get("chat_input_text", "").strip()
        if not msg_to_send:
            st.warning("Please enter a message before sending.")
        else:
            send_chat_through_supervisor(msg_to_send)
            st.session_state.clear_chat_input_next_run = True
            st.rerun()


    # =====================================================
    # ACTIVITY & ECOSYSTEM
    # =====================================================
    st.markdown("---")
    activity_count = len(st.session_state.search_activity)

    with st.expander(f"⚡ Agent & API activity ({activity_count})", expanded=False):
        m1, m2, m3 = st.columns(3)
        with m1:
            st.caption(f"Flight API: `{'Configured' if get_rapidapi_key() else 'Missing RAPIDAPI_KEY'}`")
        with m2:
            st.caption(f"Hotel API (Nuitée): `{'Configured' if get_nuitee_api_key() else 'Missing NUITEE_API_KEY'}`")
        with m3:
            st.caption(f"Calls this session: `{activity_count}`")

        if not st.session_state.search_activity:
            st.caption("No agent or API calls executed yet.")
        else:
            for activity in reversed(st.session_state.search_activity):
                tool_name = html.escape(str(activity.get("name", "Unknown")))
                args_summary = html.escape(format_call_args(activity.get("args", {})))
                status_text = html.escape(str(activity.get("status", "Executed")))
                timestamp = html.escape(str(activity.get("timestamp", "")))
                corr = activity.get("correlation_id")
                corr_suffix = f" · id:{html.escape(str(corr))}" if corr else ""
                meta_class = "activity-meta-err" if activity.get("status") in ("Error", "Rate limited") else "activity-meta"
                render_html(f"""
                <div class="activity-row">
                    <div>
                        <div class="activity-name">{tool_name}</div>
                        <div class="activity-args">{args_summary}</div>
                    </div>
                    <div class="{meta_class}">{status_text} · {timestamp}{corr_suffix}</div>
                </div>
                """)

    st.markdown("---")
    render_html("""
    <div class="section-title">Your travel ecosystem</div>
    <div class="section-subtitle">Current active agents and planned modules in Voyage AI.</div>
    """)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.markdown("### ✈️ Flight Agent")
            st.markdown("Google Flights API + empty fallback placeholder.")
            render_html('<span class="ecosystem-badge ecosystem-active">● Active</span>')
    with c2:
        with st.container(border=True):
            st.markdown("### 🏨 Hotel Agent")
            st.markdown("Nuitée LiteAPI v3.0 + empty fallback placeholder.")
            render_html('<span class="ecosystem-badge ecosystem-active">● Active</span>')
    with c3:
        with st.container(border=True):
            st.markdown("### 🧭 Travel Supervisor")
            st.markdown("Coordinates agents and preserves chat context.")
            render_html('<span class="ecosystem-badge ecosystem-active">● Active</span>')
    with c4:
        with st.container(border=True):
            st.markdown("### 💰 Budget Agent")
            st.markdown("Planned future expense optimization agent.")
            render_html('<span class="ecosystem-badge ecosystem-soon">○ Coming soon</span>')

    render_html("""
    <div style="text-align:center;color:#7f91aa;font-size:11px;padding:24px 0 8px;letter-spacing:1px;">
        VOYAGE AI &nbsp; · &nbsp; FLIGHT, HOTEL &amp; SUPERVISOR TRAVEL PLATFORM
    </div>
    """)

if __name__ == "__main__":
    main()