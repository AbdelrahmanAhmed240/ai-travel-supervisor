"""Voyage AI — Multi-Agent Flight & Hotel Travel Application (Streamlit)."""
from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from typing import Any

import streamlit as st

from agents.flight_agent import FlightAgent
from agents.hotel_agent import HotelAgent
from config import get_nuitee_api_key, get_rapidapi_key
from ui.components import (
    build_hotel_booking_html,
    extract_flight_summary,
    format_duration_seconds,
    format_stops,
    render_activity_and_ecosystem,
    render_agent_selector,
    render_flight_inputs,
    render_flight_results,
    render_header_and_hero,
    render_hotel_inputs,
    render_hotel_results,
)
from ui.styles import CUSTOM_CSS, render_html
from utils.flight_cache import execute_flight_search

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
logger = logging.getLogger(__name__)

ask_supervisor = None


@st.cache_resource
def _get_flight_agent() -> FlightAgent:
    """Cache and reuse FlightAgent across Streamlit reruns."""
    return FlightAgent(
        tool_map={
            "one_way": lambda **kw: execute_flight_search(trip_type="One-way", **kw)[0],
            "round_trip": lambda **kw: execute_flight_search(trip_type="Round-trip", **kw)[0],
            "cheapest_dates": lambda **kw: execute_flight_search(trip_type="Cheapest dates", **kw)[0],
        }
    )


@st.cache_resource
def _get_hotel_agent() -> HotelAgent:
    """Cache and reuse HotelAgent across Streamlit reruns."""
    return HotelAgent()


def _init_session_state() -> None:
    """Initialize Streamlit session state cleanly."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    defaults: dict[str, Any] = {
        "select_flight_agent": True,
        "select_hotel_agent": False,
        "flight_search_result": None,
        "flight_search_meta": None,
        "hotel_search_result": None,
        "hotel_search_meta": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if "search_activity" not in st.session_state:
        st.session_state["search_activity"] = []


def _toggle_agent(state_key: str) -> None:
    """Toggle an agent selection boolean safely before rerun."""
    st.session_state[state_key] = not bool(st.session_state.get(state_key, False))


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


def process_supervisor_message(message: str, thread_id: str = "default") -> str:
    """Process a user message lazily through the Travel Supervisor."""
    cleaned = message.strip()
    if not cleaned:
        return ""
    runner = ask_supervisor
    if runner is None:
        from supervisor.travel_supervisor import ask_supervisor as _ask_supervisor

        runner = _ask_supervisor
    return runner(cleaned, thread_id=thread_id)


def _validate_inputs(
    use_flight: bool,
    use_hotel: bool,
    flight_inputs: dict[str, Any],
    hotel_inputs: dict[str, Any],
) -> list[str]:
    """Validate selected flight and hotel trip inputs before executing searches."""
    errors: list[str] = []
    if use_flight:
        if flight_inputs["from_airport"] == flight_inputs["to_airport"]:
            errors.append("Flight origin and destination airports must be different.")
        if (
            flight_inputs["trip_type"] == "Round-trip"
            and flight_inputs.get("return_date")
            and flight_inputs["return_date"] <= flight_inputs["departure_date"]
        ):
            errors.append("Flight return date must be after departure date.")
    if use_hotel and hotel_inputs["checkout"] <= hotel_inputs["checkin"]:
        errors.append("Hotel check-out date must be after check-in date.")
    return errors


def _run_search_now(
    use_flight: bool,
    use_hotel: bool,
    flight_inputs: dict[str, Any],
    hotel_inputs: dict[str, Any],
) -> None:
    """Execute direct FlightAgent / HotelAgent searches and store results in session state."""
    corr_id = uuid.uuid4().hex[:10]
    session_id = st.session_state.session_id
    try:
        if use_flight and not use_hotel:
            with st.spinner("Flight Agent is searching live flights..."):
                f_res = _get_flight_agent().search(**flight_inputs, correlation_id=corr_id)
            st.session_state.flight_search_result = f_res.get("raw") or {"error": f_res.get("error")}
            st.session_state.flight_search_meta = _build_flight_meta(flight_inputs)
            st.session_state.hotel_search_result = None
            record_activity(
                f"FlightAgent.{f_res['tool_called']}",
                f_res["tool_args"],
                "Executed" if f_res["success"] else "Error",
                correlation_id=corr_id,
            )
        elif use_hotel and not use_flight:
            with st.spinner("Hotel Agent is searching Nuitée rates..."):
                h_res = _get_hotel_agent().search(**hotel_inputs, session_id=session_id, correlation_id=corr_id)
            st.session_state.hotel_search_result = (
                h_res["data"] if h_res["success"] else (h_res.get("data") or {"error": h_res.get("error")})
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
            flight_agent = _get_flight_agent()
            hotel_agent = _get_hotel_agent()
            with st.spinner("Searching flights and hotels..."):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    f_future = executor.submit(flight_agent.search, **flight_inputs, correlation_id=corr_id)
                    h_future = executor.submit(
                        hotel_agent.search, **hotel_inputs, session_id=session_id, correlation_id=corr_id
                    )
                    f_res = f_future.result()
                    h_res = h_future.result()
            st.session_state.flight_search_result = f_res.get("raw") or (
                {"error": f_res.get("error")} if f_res.get("error") else None
            )
            st.session_state.flight_search_meta = _build_flight_meta(flight_inputs)
            st.session_state.hotel_search_result = (
                h_res.get("data") if h_res.get("success") else (h_res.get("data") or {"error": h_res.get("error")})
            )
            st.session_state.hotel_search_meta = hotel_inputs
            record_activity("SearchNow.FlightAndHotel", {"agents": "flight, hotel"}, "Executed", correlation_id=corr_id)
    except Exception as error:
        logger.exception("Search Now failed correlation_id=%s", corr_id)
        st.error(f"Search failed ({type(error).__name__}): {error}")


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

    flight_ready = bool(get_rapidapi_key())
    hotel_ready = bool(get_nuitee_api_key())
    render_header_and_hero(flight_ready=flight_ready, hotel_ready=hotel_ready)

    render_html("""
    <div class="section-title">01 / Select agents & configure trip</div>
    <div class="section-subtitle">
        Choose one or both travel agents to display their search inputs.
    </div>
    """)

    with st.container(border=True):
        use_flight = bool(st.session_state.select_flight_agent)
        use_hotel = bool(st.session_state.select_hotel_agent)
        render_agent_selector(use_flight=use_flight, use_hotel=use_hotel, on_toggle=_toggle_agent)

        if not use_flight and not use_hotel:
            st.info(
                "No search agents selected. Select **Flight Agent** or **Hotel Agent** above to configure trip fields and search."
            )

        today = date.today()
        flight_inputs = render_flight_inputs(today) if use_flight else {}
        hotel_inputs = render_hotel_inputs(today, use_flight=use_flight, flight_inputs=flight_inputs) if use_hotel else {}

        if use_flight and use_hotel:
            route_hint = "Search Now runs **Flight Agent** and **Hotel Agent** directly."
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

        if (use_flight or use_hotel) and search_now_clicked:
            errors = _validate_inputs(use_flight, use_hotel, flight_inputs, hotel_inputs)
            if errors:
                for err in errors:
                    st.warning(err)
            else:
                _run_search_now(use_flight, use_hotel, flight_inputs, hotel_inputs)

    if st.session_state.flight_search_result is not None and st.session_state.flight_search_meta is not None:
        render_flight_results(st.session_state.flight_search_result, st.session_state.flight_search_meta)

    if st.session_state.hotel_search_result is not None and st.session_state.hotel_search_meta is not None:
        render_hotel_results(st.session_state.hotel_search_result, st.session_state.hotel_search_meta)

    render_activity_and_ecosystem(
        activities=st.session_state.search_activity,
        flight_ready=flight_ready,
        hotel_ready=hotel_ready,
    )


if __name__ == "__main__":
    main()
