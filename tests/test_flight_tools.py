from datetime import date, timedelta
from unittest.mock import Mock, patch

import pytest
import requests

from tools import flight_tools as ft


def test_validate_airports():
    assert ft._validate_airports("cai", "from_airport") == "CAI"


def test_invalid_airport():
    with pytest.raises(ValueError):
        ft._validate_airports("CAIRO", "from_airport")


def test_normalize_currency():
    assert ft.normalize_currency(" egp ") == "EGP"


def test_invalid_currency():
    with pytest.raises(ValueError):
        ft.normalize_currency("EG")


def test_validate_date_range():
    start = (date.today() + timedelta(days=5)).isoformat()
    end = (date.today() + timedelta(days=10)).isoformat()

    assert ft.validate_date_range(start, end) == (start, end)


def test_invalid_date_range():
    with pytest.raises(ValueError):
        ft.validate_date_range("2027-01-20", "2027-01-10")


def test_payload_removes_none():
    result = ft._payload(currency="egp", adults=None)

    assert result == {"currency": "EGP"}


def test_rank_flight_results():
    flights = [
        {"airline": "A", "price_as_number": 500, "duration_seconds": 8000, "stops": 1},
        {"airline": "B", "price_as_number": 300, "duration_seconds": 9000, "stops": 0},
    ]

    result = ft.rank_flight_results(flights, limit=1)

    assert result["cheapest_flight"]["airline"] == "B"
    assert len(result["top_options"]) == 1


def test_extract_booking_url():
    record = {"booking_url": "https://example.com/book"}

    assert ft.extract_booking_url(record) == "https://example.com/book"


@patch.object(ft, "_send_flight_request")
def test_oneway_search_calls_api(mock_request):
    mock_request.return_value = [{"price": 300}]

    departure = (date.today() + timedelta(days=5)).isoformat()
    result = ft.search_oneway_flights(departure, "CAI", "LHR")

    assert result == [{"price": 300}]
    mock_request.assert_called_once()


def _future_date(days=14):
    return (date.today() + timedelta(days=days)).isoformat()


def _mock_http_error(status_code):
    response = Mock(status_code=status_code)
    err = requests.exceptions.HTTPError(f"HTTP {status_code}")
    err.response = response
    response.raise_for_status.side_effect = err
    return response


def test_past_date_rejected():
    past = (date.today() - timedelta(days=2)).isoformat()

    with pytest.raises(ValueError):
        ft.search_oneway_flights(past, "CAI", "LHR")


def test_past_month_rejected():
    with pytest.raises(ValueError):
        ft.search_cheapest_dates("CAI", "LHR", month="2020-01")


def test_unsafe_booking_url_rejected():
    assert ft.is_valid_http_url("https://example.com/book") is True
    assert ft.is_valid_http_url("javascript:alert(1)") is False
    assert ft.is_valid_http_url("ftp://example.com/file") is False


def test_primary_success_does_not_call_serpapi(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-rapid-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    ok_resp = Mock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = [{"airline": "EgyptAir", "price_as_number": 280}]

    with patch.object(ft.requests, "post", return_value=ok_resp) as mock_post, patch.object(
        ft.requests, "get"
    ) as mock_get:
        result = ft.search_oneway_flights(_future_date(10), "CAI", "LHR")

    assert result == [{"airline": "EgyptAir", "price_as_number": 280}]
    mock_post.assert_called_once()
    mock_get.assert_not_called()


def test_rate_limit_429_triggers_serpapi_fallback(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-rapid-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    serp_resp = Mock()
    serp_resp.raise_for_status.return_value = None
    serp_resp.json.return_value = {
        "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=CAI-LHR"},
        "best_flights": [
            {
                "price": 320,
                "total_duration": 310,
                "flights": [
                    {
                        "airline": "EgyptAir",
                        "flight_number": "MS 777",
                        "departure_airport": {"id": "CAI", "time": "2027-01-10 09:00"},
                        "arrival_airport": {"id": "LHR", "time": "2027-01-10 14:10"},
                    }
                ],
            }
        ],
    }

    with patch.object(ft.requests, "post", return_value=_mock_http_error(429)), patch.object(
        ft.requests, "get", return_value=serp_resp
    ) as mock_get:
        result = ft.search_oneway_flights(_future_date(10), "CAI", "LHR", currency="USD")

    assert len(result) == 1
    assert result[0]["provider"] == "serpapi"
    assert result[0]["airline"] == "EgyptAir"
    assert result[0]["price_as_number"] == 320.0
    assert result[0]["stops"] == 0
    assert "google.com" in result[0]["buy_link"]
    mock_get.assert_called_once()


def test_roundtrip_fallback_to_serpapi(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-rapid-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    serp_resp = Mock()
    serp_resp.raise_for_status.return_value = None
    serp_resp.json.return_value = {
        "best_flights": [
            {
                "price": 540,
                "total_duration": 620,
                "layovers": [{"id": "IST"}],
                "flights": [
                    {
                        "airline": "Turkish Airlines",
                        "departure_airport": {"id": "CAI", "time": "08:00"},
                        "arrival_airport": {"id": "IST", "time": "10:30"},
                    },
                    {
                        "airline": "Turkish Airlines",
                        "departure_airport": {"id": "IST", "time": "12:00"},
                        "arrival_airport": {"id": "LHR", "time": "14:20"},
                    },
                ],
            }
        ]
    }

    with patch.object(ft.requests, "post", return_value=_mock_http_error(503)), patch.object(
        ft.requests, "get", return_value=serp_resp
    ):
        result = ft.search_roundtrip_flights(_future_date(10), _future_date(17), "CAI", "LHR")

    assert len(result) == 1
    assert result[0]["provider"] == "serpapi"
    assert result[0]["total_price_as_number"] == 540.0
    assert result[0]["departure_flight_airline"] == "Turkish Airlines"
    assert result[0]["total_stops"] == 1


def test_cheapest_dates_fallback_to_serpapi(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-rapid-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    next_month = (date.today().replace(day=1) + timedelta(days=32)).strftime("%Y-%m")
    serp_resp = Mock()
    serp_resp.raise_for_status.return_value = None
    serp_resp.json.return_value = {
        "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights"},
        "prices": [
            {"outbound_date": f"{next_month}-05", "return_date": f"{next_month}-10", "price": 410}
        ],
    }

    with patch.object(ft.requests, "post", return_value=_mock_http_error(429)), patch.object(
        ft.requests, "get", return_value=serp_resp
    ):
        result = ft.search_cheapest_dates("CAI", "LHR", month=next_month, nights=5)

    assert result["provider"] == "serpapi"
    assert result["dates_searched"] == 1
    assert result["dates"][0]["price"] == 410


def test_multi_airport_fallback_joins_codes(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-rapid-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    serp_resp = Mock()
    serp_resp.raise_for_status.return_value = None
    serp_resp.json.return_value = {
        "best_flights": [
            {
                "price": 299,
                "flights": [
                    {
                        "airline": "BA",
                        "departure_airport": {"id": "CAI", "time": "10:00"},
                        "arrival_airport": {"id": "LHR", "time": "15:00"},
                    }
                ],
            }
        ]
    }

    with patch.object(ft.requests, "post", return_value=_mock_http_error(500)), patch.object(
        ft.requests, "get", return_value=serp_resp
    ) as mock_get:
        result = ft.search_oneway_multi_airport(_future_date(12), ["cai", "spx"], ["lhr", "lgw"])

    assert result[0]["provider"] == "serpapi"
    sent_params = mock_get.call_args.kwargs["params"]
    assert sent_params["departure_id"] == "CAI,SPX"
    assert sent_params["arrival_id"] == "LHR,LGW"


def test_auth_error_401_skips_fallback(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "bad-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    with patch.object(ft.requests, "post", return_value=_mock_http_error(401)), patch.object(
        ft.requests, "get"
    ) as mock_get:
        result = ft.search_oneway_flights(_future_date(10), "CAI", "LHR")

    assert result["error_code"] == "AUTH_ERROR"
    mock_get.assert_not_called()


def test_both_providers_fail_returns_all_providers_failed(monkeypatch):
    monkeypatch.setenv("RAPIDAPI_KEY", "test-rapid-key")
    monkeypatch.setenv("FLIGHT_FALLBACK_URL", "test-serp-key")

    with patch.object(
        ft.requests, "post", side_effect=requests.exceptions.Timeout("timed out")
    ), patch.object(
        ft.requests, "get", side_effect=requests.exceptions.ConnectionError("serp down")
    ):
        result = ft.search_oneway_flights(_future_date(10), "CAI", "LHR")

    assert result["error_code"] == "ALL_PROVIDERS_FAILED"
    assert result["primary_error"]
    assert result["fallback_error"]


def test_payload_drops_non_positive_max_price():
    assert "max_price" not in ft._payload(departure_date=_future_date(10), max_price=0)
    assert "max_price" not in ft._payload(departure_date=_future_date(10), max_price=-50)
    assert ft._payload(departure_date=_future_date(10), max_price=400)["max_price"] == 400
