from datetime import date, timedelta
from unittest.mock import patch

import app
import config
from utils import airports, flight_cache


def _future_date(days=10):
    return (date.today() + timedelta(days=days)).isoformat()


def test_format_duration_seconds():
    assert app.format_duration_seconds(3600) == "1 hr"
    assert app.format_duration_seconds(5400) == "1 hr 30 min"
    assert app.format_duration_seconds(0) == "N/A"
    assert app.format_duration_seconds(True) == "N/A"


def test_format_stops():
    assert app.format_stops(0) == "Direct"
    assert app.format_stops(1) == "1 stop"
    assert app.format_stops(2) == "2 stops"
    assert app.format_stops(None) == "Stops N/A"


def test_extract_flight_summary_oneway():
    summary = app.extract_flight_summary(
        {
            "airline": "EgyptAir",
            "from_airport": "CAI",
            "to_airport": "LHR",
            "price_as_number": 320,
            "currency": "USD",
            "duration_seconds": 18000,
            "stops": 0,
        },
        is_roundtrip=False,
    )

    assert summary["airline"] == "EgyptAir"
    assert summary["price"] == "USD 320"
    assert summary["stops_label"] == "Direct"
    assert summary["is_direct"] is True


def test_airports_helpers():
    label = airports.format_airport_option("CAI")
    by_code = airports.find_location_by_text("CAI")
    by_city = airports.find_location_by_text("Cairo")
    destinations = airports.get_hotel_destinations()

    assert "CAI" in label
    assert by_code["iata_code"] == "CAI"
    assert by_city["country_code"] == "EG"
    assert len(destinations) > 0


def test_flight_cache_hit_and_miss():
    flight_cache.clear_flight_search_cache()
    dep = _future_date(12)

    try:
        with patch.object(
            flight_cache,
            "search_oneway_flights",
            return_value=[{"airline": "EgyptAir", "price_as_number": 300}],
        ) as mock_search:
            first, hit_1 = flight_cache.execute_flight_search(
                trip_type="One-way",
                from_airport="CAI",
                to_airport="LHR",
                departure_date=dep,
                currency="usd",
            )
            second, hit_2 = flight_cache.execute_flight_search(
                trip_type="One-way",
                from_airport="CAI",
                to_airport="LHR",
                departure_date=dep,
                currency="USD",
            )

        assert hit_1 is False
        assert hit_2 is True
        assert first == second
        mock_search.assert_called_once()
    finally:
        flight_cache.clear_flight_search_cache()


def test_flight_cache_does_not_cache_errors():
    flight_cache.clear_flight_search_cache()
    dep = _future_date(15)

    try:
        with patch.object(
            flight_cache,
            "search_oneway_flights",
            side_effect=[
                {"error": "Rate limited", "error_code": "RATE_LIMITED"},
                [{"airline": "EgyptAir", "price_as_number": 310}],
            ],
        ) as mock_search:
            err_res, err_hit = flight_cache.execute_flight_search(
                trip_type="One-way",
                from_airport="CAI",
                to_airport="LHR",
                departure_date=dep,
            )
            ok_res, ok_hit = flight_cache.execute_flight_search(
                trip_type="One-way",
                from_airport="CAI",
                to_airport="LHR",
                departure_date=dep,
            )

        assert err_hit is False
        assert err_res["error_code"] == "RATE_LIMITED"
        assert ok_hit is False
        assert ok_res[0]["airline"] == "EgyptAir"
        assert mock_search.call_count == 2
    finally:
        flight_cache.clear_flight_search_cache()


def test_config_get_serpapi_key(monkeypatch):
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "https://custom.example.com")
    monkeypatch.setenv("HOTEL_FALLBACK_URL", "")
    assert config.get_serpapi_key("FLIGHT_FALLBACK_URL") is None
    assert config.get_serpapi_key() is None

    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "flight-fallback-token")
    assert config.get_serpapi_key("FLIGHT_FALLBACK_URL") == "flight-fallback-token"
    assert config.get_serpapi_key() == "flight-fallback-token"

    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "")
    monkeypatch.setenv("HOTEL_FALLBACK_URL", "hotel-fallback-token")
    assert config.get_serpapi_key("HOTEL_FALLBACK_URL") == "hotel-fallback-token"
    assert config.get_serpapi_key() == "hotel-fallback-token"


def test_build_hotel_booking_html_handles_direct_search_and_missing_urls():
    direct_html = app.build_hotel_booking_html({"booking_url": "https://hotel.example.com/book?id=1"})
    assert 'href="https://hotel.example.com/book?id=1"' in direct_html
    assert "Book Hotel" in direct_html

    fallback_html = app.build_hotel_booking_html({"search_url": "https://www.google.com/travel/hotels?q=Grand"})
    assert 'href="https://www.google.com/travel/hotels?q=Grand"' in fallback_html
    assert "Find Booking Options" in fallback_html

    unsafe_html = app.build_hotel_booking_html({"booking_url": "javascript:alert(1)", "search_url": None})
    assert "Booking link unavailable" in unsafe_html
    assert "href=" not in unsafe_html


def test_app_process_supervisor_message_and_no_bottom_chatbox():
    with patch.object(app, "ask_supervisor", return_value="Flight reply") as mock_ask:
        reply = app.process_supervisor_message("  Find flights to London  ", thread_id="t1")
        empty_reply = app.process_supervisor_message("   ", thread_id="t1")

    assert reply == "Flight reply"
    assert empty_reply == ""
    mock_ask.assert_called_once_with("Find flights to London", thread_id="t1")

    with open("app.py", encoding="utf-8") as fh:
        source = fh.read()
    assert "btn_send_chat" not in source
    assert "st.chat_message" not in source
    assert "02 / Travel Supervisor Chat" not in source


def test_startup_import_skips_langchain():
    import subprocess
    import sys

    code = (
        "import sys; import app; "
        "assert 'langchain' not in sys.modules; "
        "assert 'langgraph' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
