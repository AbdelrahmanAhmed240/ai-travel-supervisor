"""Voyage AI — Live Flight Search Application (Streamlit Frontend)."""

from __future__ import annotations

import html
import logging
import textwrap
from datetime import date, datetime, timedelta
from typing import Any

import streamlit as st

from config import get_rapidapi_key
from core.errors import (
    format_user_error_message,
    is_rate_limited_error,
    sanitize_api_error,
)
from core.logging_config import configure_logging, generate_correlation_id
from core.url_utils import extract_booking_url, is_valid_http_url
from core.validators import normalize_currency
from services.flight_processing import (
    normalize_cheapest_dates_results,
    rank_flight_results,
)
from utils.airports import AIRPORT_CODES, format_airport_option
from utils.flight_cache import execute_flight_search

configure_logging()
logger = logging.getLogger(__name__)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Voyage AI | Live Flight Search",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUPPORTED_CURRENCIES: tuple[str, ...] = ("USD", "EUR", "EGP", "GBP", "SAR", "AED")
TRIP_TYPES: tuple[str, ...] = ("One-way", "Round-trip", "Cheapest dates")


# =====================================================
# SESSION STATE
# =====================================================

if "search_result" not in st.session_state:
    st.session_state.search_result = None

if "search_meta" not in st.session_state:
    st.session_state.search_meta = None

if "search_activity" not in st.session_state:
    st.session_state.search_activity = []


# =====================================================
# HELPERS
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
        label = f"{first_day.strftime('%B %Y')} ({ym})"
        months.append((ym, label))

        month += 1
        if month > 12:
            month = 1
            year += 1

    return months


def format_call_args(args: dict[str, Any]) -> str:
    """Format flight search call arguments concisely for the activity log."""
    if not args:
        return "No arguments"
    return ", ".join(f"{key}={value}" for key, value in args.items())


def record_search_activity(
    name: str,
    args: dict[str, Any],
    status: str,
    correlation_id: str | None = None,
) -> None:
    """Record a flight search tool call in session state."""
    st.session_state.search_activity.append(
        {
            "name": name,
            "args": args,
            "status": status,
            "correlation_id": correlation_id,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }
    )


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


def extract_flight_summary(flight: dict[str, Any], is_roundtrip: bool) -> dict[str, Any]:
    """Normalize one-way and round-trip API flight records for UI rendering."""
    price = flight.get("total_price") if is_roundtrip else flight.get("price")
    if not price:
        num = flight.get("total_price_as_number") if is_roundtrip else flight.get("price_as_number")
        price = f"{num}" if num is not None else "N/A"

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
        "price": str(price),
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
) -> None:
    """Render a Cheapest or Shortest flight highlight card."""
    info = extract_flight_summary(flight, is_roundtrip)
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
) -> None:
    """Render a detailed flight option card with verified details and booking link."""
    info = extract_flight_summary(flight, is_roundtrip)

    tags: list[str] = []
    if is_cheapest:
        tags.append('<span class="flight-tag tag-cheapest">Cheapest</span>')
    if is_shortest:
        tags.append('<span class="flight-tag tag-shortest">Shortest</span>')
    if info["is_direct"]:
        tags.append('<span class="flight-tag tag-direct">Direct</span>')
    else:
        tags.append(f'<span class="flight-tag tag-stops">{html.escape(info["stops_label"])}</span>')

    tags_html = "".join(tags)

    return_leg_html = ""
    if is_roundtrip and (info["return_depart"] or info["return_arrive"]):
        ret_airline = info["return_airline"] or info["outbound_airline"]
        ret_meta_parts = [p for p in (info["return_duration"], info["return_stops"]) if p]
        ret_meta = " · ".join(ret_meta_parts)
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

    out_meta_parts = [p for p in (info["outbound_duration"], info["outbound_stops"]) if p]
    out_meta = " · ".join(out_meta_parts)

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
                <div class="flight-tags">{tags_html}</div>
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


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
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
    color: var(--text);
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 1200px;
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

/* Header */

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
    gap: 10px;
    padding-top: 4px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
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

/* Hero */

.hero {
    padding: 32px 0 22px;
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
    font-size: clamp(32px, 4.4vw, 48px);
    font-weight: 700;
    line-height: 1.14;
    letter-spacing: -1.4px;
}

.hero-accent {
    color: #a78bfa;
}

.hero-subtitle {
    max-width: 640px;
    margin-top: 12px;
    color: var(--muted);
    font-size: 15px;
    line-height: 1.7;
}

/* Section headers */

.section-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 700;
}

.section-subtitle {
    margin-top: 4px;
    margin-bottom: 16px;
    color: var(--muted);
    font-size: 13.5px;
}

/* Search container */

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
    width: 36px;
    height: 36px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    background: var(--accent-soft);
    font-size: 17px;
    flex-shrink: 0;
}

.card-heading-title {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
}

.card-description {
    margin-left: 48px;
    margin-bottom: 14px;
    color: var(--muted);
    font-size: 12.5px;
}

/* Inputs & Labels */

.stApp label {
    color: #dbe5f3 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.4px;
}

.stDateInput input {
    background: var(--surface-input) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    min-height: 44px;
}

.stDateInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}

div[data-baseweb="select"] > div {
    background: var(--surface-input) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    min-height: 44px;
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

div[role="radiogroup"] {
    gap: 10px;
}

/* Buttons */

.stButton button,
.stFormSubmitButton button {
    min-height: 46px;
    border: 1px solid rgba(139, 92, 246, 0.5);
    border-radius: 10px;
    background: var(--accent);
    color: #ffffff !important;
    font-weight: 600;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: var(--accent-hover);
    border-color: #a78bfa;
}

/* Summary banner */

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

/* Highlight cards */

.highlight-card {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
}

.highlight-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}

.highlight-badge {
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}

.badge-cheapest {
    background: rgba(52, 211, 153, 0.15);
    border: 1px solid rgba(52, 211, 153, 0.4);
    color: #6ee7b7;
}

.badge-shortest {
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: #7dd3fc;
}

.highlight-price {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 24px;
    font-weight: 700;
    color: var(--text);
}

.highlight-airline {
    margin-top: 10px;
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
}

.highlight-meta {
    margin-top: 4px;
    color: var(--muted);
    font-size: 13px;
}

.highlight-footer {
    margin-top: 12px;
}

.book-link-inline {
    color: var(--cyan) !important;
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
}

.book-link-inline:hover {
    text-decoration: underline;
}

/* Flight cards */

.flight-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}

.flight-card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    flex-wrap: wrap;
}

.flight-airline {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 17px;
    font-weight: 700;
    color: var(--text);
}

.flight-route {
    margin-top: 3px;
    color: var(--muted);
    font-size: 13px;
}

.flight-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 10px;
}

.flight-tag {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
}

.tag-cheapest {
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
}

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

.flight-price-col {
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 8px;
}

.flight-price {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 24px;
    font-weight: 700;
    color: var(--text);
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
    transition: background-color 0.15s ease;
}

.book-btn:hover {
    background: var(--accent-hover);
}

.legs-container {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 10px;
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

.leg-details strong {
    color: var(--text);
}

.muted-note {
    color: var(--muted);
    font-size: 12px;
}

.disclaimer-box {
    margin-top: 16px;
    padding: 12px 16px;
    border-radius: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 12.5px;
}

/* Cheapest dates table */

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
    font-weight: 600;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}

.dates-table td {
    padding: 11px 16px;
    color: var(--text-body);
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}

.dates-table tr:last-child td {
    border-bottom: none;
}

.dates-table tr:hover td {
    background: rgba(255, 255, 255, 0.02);
}

.price-cell {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    color: var(--text) !important;
}

/* Expander & Activity Log */

div[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    overflow: hidden;
}

div[data-testid="stExpander"] details {
    background: var(--surface) !important;
    border: none !important;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary:hover,
div[data-testid="stExpander"] summary:focus {
    background: var(--surface-2) !important;
    color: var(--text) !important;
    font-weight: 600 !important;
    padding: 12px 16px !important;
}

div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span,
div[data-testid="stExpander"] summary svg {
    color: var(--text) !important;
    fill: var(--text) !important;
}

div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background: var(--surface) !important;
    padding: 14px 16px 16px !important;
}

div[data-testid="stCaptionContainer"],
div[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
    font-size: 13px !important;
}

div[data-testid="stCaptionContainer"] code {
    background: var(--surface-2) !important;
    color: #e2e8f0 !important;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 12px;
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

.activity-name {
    color: var(--text);
    font-weight: 600;
    font-size: 13px;
}

.activity-args {
    color: var(--muted);
    font-size: 12px;
    font-family: monospace;
}

.activity-meta {
    color: #6ee7b7;
    font-size: 11.5px;
    font-weight: 600;
}

.activity-meta-err {
    color: #fca5a5;
    font-size: 11.5px;
    font-weight: 600;
}

/* Ecosystem badges */

.ecosystem-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.3px;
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

/* Alerts & Divider */

div[data-testid="stAlert"] {
    border-radius: 10px !important;
    background: var(--surface-2) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text) !important;
}

div[data-testid="stAlert"] p {
    color: var(--text) !important;
}

hr {
    border-color: var(--border) !important;
    margin: 26px 0 !important;
}

div[data-testid="stVerticalBlock"] {
    gap: 0.75rem;
}

</style>
""", unsafe_allow_html=True)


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
    if get_rapidapi_key():
        status_badge = '<span class="status-pill status-online"><span class="status-dot"></span>FLIGHT SEARCH READY</span>'
    else:
        status_badge = '<span class="status-pill status-warn"><span class="status-dot status-dot-warn"></span>RAPIDAPI KEY MISSING</span>'

    render_html(f'<div class="status-wrap">{status_badge}</div>')


# =====================================================
# HERO SECTION
# =====================================================

render_html("""
<div class="hero">
    <div class="eyebrow">LIVE FLIGHT SEARCH</div>
    <div class="hero-title">
        Your journey.<br>
        <span class="hero-accent">Intelligently planned.</span>
    </div>
    <div class="hero-subtitle">
        Search and compare real-time one-way, round-trip, and cheapest-date flights
        with verified prices, durations, stops, and direct booking links.
    </div>
</div>
""")


# =====================================================
# FLIGHT SEARCH FORM
# =====================================================

render_html("""
<div class="section-title">Search flights</div>
<div class="section-subtitle">
    Choose your trip type, airports, dates, and preferred currency.
</div>
""")

with st.container(border=True):
    render_html("""
    <div class="card-heading">
        <div class="card-icon">🧭</div>
        <div class="card-heading-title">Trip type</div>
    </div>
    <div class="card-description">
        Select one-way, round-trip, or flexible cheapest dates across a month.
    </div>
    """)

    trip_type = st.radio(
        "TRIP TYPE",
        options=TRIP_TYPES,
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 4px'></div>", unsafe_allow_html=True)

    render_html("""
    <div class="card-heading">
        <div class="card-icon">🌍</div>
        <div class="card-heading-title">Route & schedule</div>
    </div>
    <div class="card-description">
        Type a city, airport name, or 3-letter IATA code to filter the airport lists.
    </div>
    """)

    default_from_idx = AIRPORT_CODES.index("CAI") if "CAI" in AIRPORT_CODES else 0
    default_to_idx = AIRPORT_CODES.index("RUH") if "RUH" in AIRPORT_CODES else 1
    today = date.today()

    with st.form("flight_search_form"):
        col_from, col_to = st.columns(2)

        with col_from:
            origin_code = st.selectbox(
                "ORIGIN AIRPORT",
                options=AIRPORT_CODES,
                index=default_from_idx,
                format_func=format_airport_option,
            )

        with col_to:
            destination_code = st.selectbox(
                "DESTINATION AIRPORT",
                options=AIRPORT_CODES,
                index=default_to_idx,
                format_func=format_airport_option,
            )

        departure_date: date | None = None
        return_date: date | None = None
        target_month: str | None = None

        if trip_type == "One-way":
            col_depart, col_currency = st.columns(2)
            with col_depart:
                departure_date = st.date_input(
                    "DEPARTURE DATE",
                    value=today + timedelta(days=30),
                    min_value=today,
                )
            with col_currency:
                currency = st.selectbox("CURRENCY", options=SUPPORTED_CURRENCIES)

        elif trip_type == "Round-trip":
            col_depart, col_return, col_currency = st.columns(3)
            with col_depart:
                departure_date = st.date_input(
                    "DEPARTURE DATE",
                    value=today + timedelta(days=30),
                    min_value=today,
                )
            with col_return:
                return_date = st.date_input(
                    "RETURN DATE",
                    value=today + timedelta(days=37),
                    min_value=today + timedelta(days=1),
                )
            with col_currency:
                currency = st.selectbox("CURRENCY", options=SUPPORTED_CURRENCIES)

        else:
            month_options = get_upcoming_months(count=12)
            month_values = [item[0] for item in month_options]
            month_labels = dict(month_options)

            col_month, col_currency = st.columns(2)
            with col_month:
                target_month = st.selectbox(
                    "TRAVEL MONTH",
                    options=month_values,
                    index=min(1, len(month_values) - 1),
                    format_func=lambda ym: month_labels[ym],
                )
            with col_currency:
                currency = st.selectbox("CURRENCY", options=SUPPORTED_CURRENCIES)

        submitted = st.form_submit_button(
            "✈  Search Flights",
            width="stretch",
        )

    if submitted:
        if origin_code == destination_code:
            st.warning("Origin and destination airports must be different.")
        elif (
            trip_type == "Round-trip"
            and departure_date is not None
            and return_date is not None
            and return_date <= departure_date
        ):
            st.warning("Return date must be after the departure date.")
        else:
            corr_id = generate_correlation_id()
            try:
                clean_currency = normalize_currency(currency)
                with st.spinner("Searching live flights..."):
                    if trip_type == "One-way" and departure_date is not None:
                        call_name = "search_oneway_flights"
                        dep_iso = departure_date.isoformat()
                        ret_iso = None
                        month_val = None
                        call_args = {
                            "departure_date": dep_iso,
                            "from_airport": origin_code,
                            "to_airport": destination_code,
                            "currency": clean_currency,
                        }
                        schedule_label = dep_iso

                    elif (
                        trip_type == "Round-trip"
                        and departure_date is not None
                        and return_date is not None
                    ):
                        call_name = "search_roundtrip_flights"
                        dep_iso = departure_date.isoformat()
                        ret_iso = return_date.isoformat()
                        month_val = None
                        call_args = {
                            "departure_date": dep_iso,
                            "return_date": ret_iso,
                            "from_airport": origin_code,
                            "to_airport": destination_code,
                            "currency": clean_currency,
                        }
                        schedule_label = f"{dep_iso} → {ret_iso}"

                    else:
                        call_name = "search_cheapest_dates"
                        dep_iso = None
                        ret_iso = None
                        month_val = target_month or today.strftime("%Y-%m")
                        call_args = {
                            "from_airport": origin_code,
                            "to_airport": destination_code,
                            "month": month_val,
                            "currency": clean_currency,
                        }
                        schedule_label = f"Month: {month_val}"

                    raw_result, from_cache = execute_flight_search(
                        trip_type=trip_type,
                        from_airport=origin_code,
                        to_airport=destination_code,
                        departure_date=dep_iso,
                        return_date=ret_iso,
                        month=month_val,
                        currency=clean_currency,
                        correlation_id=corr_id,
                    )

                if from_cache:
                    call_status = "Cached"
                elif is_rate_limited_error(raw_result):
                    call_status = "Rate limited"
                elif isinstance(raw_result, dict) and raw_result.get("error"):
                    call_status = "Error"
                else:
                    call_status = "Executed"

                record_search_activity(
                    call_name,
                    call_args,
                    call_status,
                    correlation_id=corr_id,
                )

                st.session_state.search_result = raw_result
                st.session_state.search_meta = {
                    "trip_type": trip_type,
                    "origin": origin_code,
                    "destination": destination_code,
                    "schedule": schedule_label,
                    "currency": clean_currency,
                    "from_cache": from_cache,
                    "correlation_id": corr_id,
                }

            except ValueError as error:
                logger.warning(
                    "Invalid search parameters correlation_id=%s error=%s",
                    corr_id,
                    error,
                )
                st.error(f"Invalid search parameters: {error}")
            except Exception:
                logger.exception(
                    "Unexpected flight search failure correlation_id=%s",
                    corr_id,
                )
                st.error(
                    "An unexpected error occurred while searching for flights. Please try again."
                )


# =====================================================
# FLIGHT RESULTS
# =====================================================

if st.session_state.search_result is not None and st.session_state.search_meta is not None:
    st.markdown("---")

    meta = st.session_state.search_meta
    raw_result = st.session_state.search_result
    result_trip_type = meta["trip_type"]

    render_html("""
    <div class="section-title">Flight results</div>
    <div class="section-subtitle">
        Live quotes returned directly from the Google Flights API.
    </div>
    """)

    if isinstance(raw_result, dict) and raw_result.get("error"):
        safe_error = sanitize_api_error(raw_result)
        error_text = format_user_error_message(safe_error)
        if is_rate_limited_error(safe_error):
            st.warning(error_text)
        else:
            st.error(error_text)

    elif result_trip_type == "Cheapest dates":
        normalized = normalize_cheapest_dates_results(
            raw_result,
            default_currency=meta["currency"],
        )

        if normalized.get("error"):
            st.error(str(normalized["error"]))
        elif not normalized.get("dates"):
            st.info(
                "No cheapest-date prices were returned for this route and month. "
                "Try a different month or route."
            )
        else:
            dates_list: list[dict[str, Any]] = normalized["dates"]
            cheapest_entry: dict[str, Any] | None = normalized.get("cheapest")
            res_currency = normalized["currency"]
            has_return_dates = any(item.get("return_date") for item in dates_list)

            cache_chip = (
                '<span class="stat-chip">Cached (5m TTL)</span>'
                if meta.get("from_cache")
                else ""
            )

            render_html(f"""
            <div class="summary-bar">
                <div>
                    <div class="summary-route">
                        {html.escape(meta["origin"])} → {html.escape(meta["destination"])}
                    </div>
                    <div class="summary-sub">
                        Cheapest dates &nbsp;·&nbsp; {html.escape(meta["schedule"])}
                        &nbsp;·&nbsp; Currency: {html.escape(str(res_currency))}
                    </div>
                </div>
                <div class="summary-stats">
                    <span class="stat-chip">Dates with prices: {len(dates_list)}</span>
                    {cache_chip}
                </div>
            </div>
            """)

            if isinstance(cheapest_entry, dict):
                dep_d = cheapest_entry.get("departure_date") or "N/A"
                ret_d = cheapest_entry.get("return_date")
                low_price = cheapest_entry.get("price", "N/A")
                date_line = f"{dep_d} → {ret_d}" if ret_d else str(dep_d)
                cheapest_url = cheapest_entry.get("buy_link")

                cheapest_link_html = (
                    f'<a class="book-link-inline" href="{html.escape(cheapest_url, quote=True)}" '
                    f'target="_blank" rel="noopener noreferrer">View / Book Flight ↗</a>'
                    if is_valid_http_url(cheapest_url)
                    else '<span class="muted-note">Booking link unavailable (calendar endpoint returns fare estimates only — run a One-way or Round-trip search for live airline booking links)</span>'
                )

                render_html(f"""
                <div class="highlight-card">
                    <div class="highlight-top">
                        <span class="highlight-badge badge-cheapest">Cheapest Date</span>
                        <span class="highlight-price">{html.escape(str(res_currency))} {html.escape(str(low_price))}</span>
                    </div>
                    <div class="highlight-airline">Best departure: {html.escape(date_line)}</div>
                    <div class="highlight-footer">{cheapest_link_html}</div>
                </div>
                """)

            return_header = "<th>Return Date</th>" if has_return_dates else ""
            row_html_parts: list[str] = []

            for entry in dates_list:
                dep_val = html.escape(str(entry.get("departure_date") or "N/A"))
                ret_cell = (
                    f"<td>{html.escape(str(entry.get('return_date') or '—'))}</td>"
                    if has_return_dates
                    else ""
                )
                price_val = html.escape(f"{res_currency} {entry.get('price')}")
                entry_url = entry.get("buy_link")

                if is_valid_http_url(entry_url):
                    booking_cell = (
                        f'<a class="book-link-inline" href="{html.escape(entry_url, quote=True)}" '
                        f'target="_blank" rel="noopener noreferrer">View / Book Flight ↗</a>'
                    )
                else:
                    booking_cell = '<span class="muted-note">Booking link unavailable</span>'

                row_html_parts.append(
                    f"<tr><td>{dep_val}</td>{ret_cell}"
                    f'<td class="price-cell">{price_val}</td>'
                    f"<td>{booking_cell}</td></tr>"
                )

            table_html = (
                '<div class="dates-table-wrap"><table class="dates-table">'
                f"<thead><tr><th>Departure Date</th>{return_header}"
                f"<th>Estimated Price ({html.escape(str(res_currency))})</th>"
                "<th>Booking</th></tr></thead>"
                f"<tbody>{''.join(row_html_parts)}</tbody></table></div>"
            )
            render_html(table_html)

            render_html("""
            <div class="disclaimer-box">
                Calendar prices are fare estimates returned by the Google Flights API.
                When booking links are not provided by the calendar endpoint, select your preferred
                date in One-way or Round-trip mode to retrieve live airline itineraries and booking links.
            </div>
            """)

    else:
        is_roundtrip = result_trip_type == "Round-trip"
        ranked = rank_flight_results(raw_result, limit=None)

        if ranked.get("error"):
            st.info(
                f"No flight options could be displayed: {ranked['error']}"
            )
        else:
            options: list[dict[str, Any]] = ranked.get("top_options", [])
            cheapest_flight: dict[str, Any] | None = ranked.get("cheapest_flight")
            shortest_flight: dict[str, Any] | None = ranked.get("shortest_flight")
            direct_count = ranked.get("direct_flights_count", 0)

            cache_chip = (
                '<span class="stat-chip">Cached (5m TTL)</span>'
                if meta.get("from_cache")
                else ""
            )

            render_html(f"""
            <div class="summary-bar">
                <div>
                    <div class="summary-route">
                        {html.escape(meta["origin"])} → {html.escape(meta["destination"])}
                    </div>
                    <div class="summary-sub">
                        {html.escape(result_trip_type)} &nbsp;·&nbsp; {html.escape(meta["schedule"])}
                        &nbsp;·&nbsp; Currency: {html.escape(meta["currency"])}
                    </div>
                </div>
                <div class="summary-stats">
                    <span class="stat-chip">{len(options)} unique options</span>
                    <span class="stat-chip">{direct_count} direct</span>
                    {cache_chip}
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
                        )
                with hl_right:
                    if shortest_flight:
                        render_highlight_card(
                            "Shortest Option",
                            "badge-shortest",
                            shortest_flight,
                            is_roundtrip,
                        )

            cheapest_link = (cheapest_flight or {}).get("buy_link")
            shortest_link = (shortest_flight or {}).get("buy_link")

            for flight in options:
                f_link = flight.get("buy_link")
                is_cheapest = (
                    flight is cheapest_flight
                    or (bool(cheapest_link) and f_link == cheapest_link)
                )
                is_shortest = (
                    flight is shortest_flight
                    or (bool(shortest_link) and f_link == shortest_link)
                )
                render_flight_card(
                    flight,
                    is_roundtrip=is_roundtrip,
                    is_cheapest=is_cheapest,
                    is_shortest=is_shortest,
                )

            render_html("""
            <div class="disclaimer-box">
                Prices and availability are live quotes returned by the Google Flights API
                and may change at any time. Confirm final fares and complete booking directly
                on the provider's booking website.
            </div>
            """)


# =====================================================
# SEARCH ACTIVITY & TOOL CALLS
# =====================================================

st.markdown("---")

activity_count = len(st.session_state.search_activity)
expander_label = f"⚡ Flight search activity & API calls ({activity_count})"

with st.expander(expander_label, expanded=activity_count > 0):
    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
        api_state = "Configured" if get_rapidapi_key() else "Missing RAPIDAPI_KEY"
        st.caption(f"RapidAPI status: `{api_state}`")
    with meta_col2:
        st.caption(f"API calls this session: `{activity_count}`")

    if not st.session_state.search_activity:
        st.caption("No flight search API calls have been executed yet.")
    else:
        for activity in reversed(st.session_state.search_activity):
            tool_name = html.escape(str(activity.get("name", "Unknown tool")))
            args_summary = html.escape(format_call_args(activity.get("args", {})))
            status_text = html.escape(str(activity.get("status", "Executed")))
            timestamp = html.escape(str(activity.get("timestamp", "")))
            corr = activity.get("correlation_id")
            corr_suffix = f" · id:{html.escape(str(corr))}" if corr else ""
            meta_class = (
                "activity-meta-err"
                if activity.get("status") in ("Error", "Rate limited")
                else "activity-meta"
            )
            render_html(f"""
            <div class="activity-row">
                <div>
                    <div class="activity-name">{tool_name}</div>
                    <div class="activity-args">{args_summary}</div>
                </div>
                <div class="{meta_class}">{status_text} · {timestamp}{corr_suffix}</div>
            </div>
            """)


# =====================================================
# TRAVEL ECOSYSTEM
# =====================================================

st.markdown("---")

render_html("""
<div class="section-title">Your travel ecosystem</div>
<div class="section-subtitle">
    Current implementation status of Voyage AI capabilities.
</div>
""")

agent1, agent2, agent3 = st.columns(3)

with agent1:
    with st.container(border=True):
        st.markdown("### ✈️ Flight Agent")
        st.markdown("Search and compare live flight offers via Google Flights API.")
        render_html('<span class="ecosystem-badge ecosystem-active">● Active</span>')

with agent2:
    with st.container(border=True):
        st.markdown("### 🏨 Hotel Agent")
        st.markdown("Discover accommodation and compare stays.")
        render_html('<span class="ecosystem-badge ecosystem-soon">○ Coming soon</span>')

with agent3:
    with st.container(border=True):
        st.markdown("### 💰 Budget Agent")
        st.markdown("Estimate and optimize your travel expenses.")
        render_html('<span class="ecosystem-badge ecosystem-soon">○ Coming soon</span>')


# =====================================================
# FOOTER
# =====================================================

render_html("""
<div style="
    text-align:center;
    color:#7f91aa;
    font-size:11px;
    padding:28px 0 8px;
    letter-spacing:1px;
">
    VOYAGE AI &nbsp; · &nbsp; LIVE FLIGHT SEARCH
</div>
""")
