"""Offline unit tests for Flight tools, URL safety, ranking, caching, and UI."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from streamlit.testing.v1 import AppTest

import tools.flight_tools as flight_tools_module
from agents.flight_agent import (
    FlightAgent,
    get_flight_agent,
    one_way_flight_search,
    validate_agent_date,
)
from tools.flight_tools import (
    CHEAPEST_DATES_ENDPOINT,
    ONEWAY_ENDPOINT,
    ONEWAY_MULTI_AIRPORT_ENDPOINT,
    ROUNDTRIP_ENDPOINT,
    ROUNDTRIP_MULTI_AIRPORT_ENDPOINT,
    deduplicate_flights,
    extract_booking_url,
    is_valid_http_url,
    normalize_currency,
    rank_flight_results,
    search_cheapest_dates,
    search_oneway_flights,
    search_oneway_multi_airport,
    search_roundtrip_flights,
    search_roundtrip_multi_airport,
    validate_airports,
    validate_date_range,
    validate_future_date,
    validate_month,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_ROOT / "app.py")


def _future_date(days_ahead: int = 30) -> str:
    return (date.today() + timedelta(days=days_ahead)).isoformat()


def _future_month(months_ahead: int = 2) -> str:
    today = date.today()
    month = today.month + months_ahead
    year = today.year + (month - 1) // 12
    month = ((month - 1) % 12) + 1
    return f"{year:04d}-{month:02d}"


def _mock_json_response(payload: object) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def _mock_http_error(
    status_code: int,
    body: str = "",
    headers: dict[str, str] | None = None,
) -> requests.exceptions.HTTPError:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = body
    resp.headers = headers or {}
    return requests.exceptions.HTTPError(response=resp)


class TestURLValidation(unittest.TestCase):
    """Verify strict urlparse-based HTTP/HTTPS URL validation."""

    def test_accepts_legitimate_airline_and_booking_urls(self) -> None:
        valid_urls = [
            "https://www.google.com/travel/flights?tfs=abc123",
            "https://www.egyptair.com/en/book/flight",
            "https://www.emirates.com/booking/confirm",
            "https://www.turkishairlines.com/en-int/flights/",
            "http://flights.example.com/book",
        ]
        for url in valid_urls:
            with self.subTest(url=url):
                self.assertTrue(is_valid_http_url(url))

    def test_rejects_loopback_private_link_local_credentials_and_bad_schemes(self) -> None:
        invalid_urls = [
            None,
            "",
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "ftp://example.com/file",
            "http://localhost",
            "http://127.0.0.1/admin",
            "https://[::1]/book",
            "http://10.0.0.1/internal",
            "http://192.168.1.10/router",
            "http://169.254.169.254/latest/meta-data/",
            "https://user:pass@google.com/flights",
            "https://example..com/path",
            "https://example.com/has space",
        ]
        for url in invalid_urls:
            with self.subTest(url=url):
                self.assertFalse(is_valid_http_url(url))

    def test_extract_booking_url_prefers_https_and_nested(self) -> None:
        self.assertEqual(
            extract_booking_url({"buy_link": "https://example.com/direct"}),
            "https://example.com/direct",
        )
        self.assertEqual(
            extract_booking_url(
                {"offer": {"booking_url": "https://example.com/nested"}}
            ),
            "https://example.com/nested",
        )
        self.assertEqual(
            extract_booking_url(
                {
                    "buy_link": "http://airline.example.com/insecure",
                    "booking_url": "https://airline.example.com/secure",
                }
            ),
            "https://airline.example.com/secure",
        )
        self.assertIsNone(extract_booking_url({"buy_link": "http://127.0.0.1/secret"}))


class TestUnifiedValidation(unittest.TestCase):
    """Verify flight tool and agent validation helpers."""

    def test_rejects_past_dates_and_invalid_ranges(self) -> None:
        past = (date.today() - timedelta(days=1)).isoformat()
        with self.assertRaises(ValueError):
            validate_future_date(past, "departure_date")

        self.assertFalse(validate_agent_date(past))
        self.assertTrue(validate_agent_date(_future_date(5)))

        d1 = _future_date(20)
        d2 = _future_date(15)
        with self.assertRaises(ValueError):
            validate_date_range(d1, d2)

    def test_month_rejects_past_and_accepts_future(self) -> None:
        today = date.today()
        current_month = today.strftime("%Y-%m")
        prev_month = (today.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")

        self.assertEqual(validate_month(current_month), current_month)
        self.assertEqual(validate_month(_future_month(3)), _future_month(3))
        with self.assertRaises(ValueError):
            validate_month(prev_month)

    def test_airport_and_currency_validation(self) -> None:
        self.assertEqual(validate_airports(" cai ", "from_airport"), "CAI")
        self.assertEqual(validate_airports(["cai", "hbe"], "from_airport"), ["CAI", "HBE"])
        with self.assertRaises(ValueError):
            validate_airports("CA1", "from_airport")

        self.assertEqual(normalize_currency(" egp "), "EGP")
        with self.assertRaises(ValueError):
            normalize_currency("EURO")

        past = (date.today() - timedelta(days=2)).isoformat()
        self.assertIn(
            "MISSING_INFORMATION",
            one_way_flight_search.invoke(
                {"departure_date": past, "from_airport": "CAI", "to_airport": "IST"}
            ),
        )


class TestFiveFlightToolsMocked(unittest.TestCase):
    """Mocked unit tests covering all five RapidAPI flight search tools."""

    @patch("tools.flight_tools.requests.post")
    def test_search_oneway_flights(self, mock_post: MagicMock) -> None:
        dep = _future_date(20)
        mock_post.return_value = _mock_json_response([{"price_as_number": 150}])

        result = search_oneway_flights(dep, " cai ", " ist ", currency="usd")
        self.assertEqual(result, [{"price_as_number": 150}])
        self.assertTrue(mock_post.call_args.args[0].endswith(ONEWAY_ENDPOINT))
        self.assertEqual(mock_post.call_args.kwargs["json"]["from_airport"], "CAI")

    @patch("tools.flight_tools.requests.post")
    def test_search_roundtrip_flights(self, mock_post: MagicMock) -> None:
        dep, ret = _future_date(20), _future_date(27)
        mock_post.return_value = _mock_json_response([{"total_price_as_number": 250}])

        result = search_roundtrip_flights(dep, ret, "cai", "cmn", currency="eur")
        self.assertEqual(result, [{"total_price_as_number": 250}])
        self.assertTrue(mock_post.call_args.args[0].endswith(ROUNDTRIP_ENDPOINT))

    @patch("tools.flight_tools.requests.post")
    def test_search_cheapest_dates(self, mock_post: MagicMock) -> None:
        target_month = _future_month(2)
        mock_post.return_value = _mock_json_response({"currency": "USD", "dates": []})
        result = search_cheapest_dates("jfk", "lax", month=target_month, nights=7)
        self.assertEqual(result, {"currency": "USD", "dates": []})
        self.assertTrue(mock_post.call_args.args[0].endswith(CHEAPEST_DATES_ENDPOINT))

    @patch("tools.flight_tools.requests.post")
    def test_search_oneway_multi_airport(self, mock_post: MagicMock) -> None:
        dep = _future_date(35)
        mock_post.return_value = _mock_json_response([{"price_as_number": 91}])
        result = search_oneway_multi_airport(dep, ["cai", "hbe"], ["ist", "saw"])
        self.assertEqual(result, [{"price_as_number": 91}])
        self.assertTrue(
            mock_post.call_args.args[0].endswith(ONEWAY_MULTI_AIRPORT_ENDPOINT)
        )

    @patch("tools.flight_tools.requests.post")
    def test_search_roundtrip_multi_airport(self, mock_post: MagicMock) -> None:
        dep, ret = _future_date(35), _future_date(42)
        mock_post.return_value = _mock_json_response([{"total_price_as_number": 238}])
        result = search_roundtrip_multi_airport(
            dep, ret, ["ath", "tlv"], ["lhr", "cdg"]
        )
        self.assertEqual(result, [{"total_price_as_number": 238}])
        self.assertTrue(
            mock_post.call_args.args[0].endswith(ROUNDTRIP_MULTI_AIRPORT_ENDPOINT)
        )


class TestHTTPErrorsAndRanking(unittest.TestCase):
    """Verify sanitized HTTP errors, 429 handling, and flight ranking."""

    @patch("tools.flight_tools.requests.post")
    def test_http_429_and_401_and_timeout(self, mock_post: MagicMock) -> None:
        with patch.dict(os.environ, {"RAPIDAPI_KEY": "test-key", "FLIGHT_FALLBACK_URL": ""}):
            mock_post.side_effect = _mock_http_error(
                429, body="SECRET_BASIC_QUOTA", headers={"Retry-After": "60"}
            )
            r429 = search_oneway_flights(_future_date(15), "CAI", "IST")
            self.assertEqual(r429["error_code"], "RATE_LIMITED")
            self.assertEqual(r429["retry_after"], "60")
            self.assertNotIn("SECRET_BASIC_QUOTA", str(r429))

            mock_post.side_effect = _mock_http_error(401, body="bad key trace")
            r401 = search_oneway_flights(_future_date(15), "CAI", "IST")
            self.assertEqual(r401["error_code"], "AUTH_ERROR")
            self.assertNotIn("bad key trace", str(r401))

            mock_post.side_effect = requests.exceptions.Timeout()
            r_to = search_oneway_flights(_future_date(15), "CAI", "IST")
            self.assertEqual(r_to["error_code"], "TIMEOUT")

    def test_dedup_and_ranking(self) -> None:
        flights = [
            {"airline": "Air Cairo", "price_as_number": 200, "duration_seconds": 8100, "stops": 0, "buy_link": "https://example.com/1"},
            {"airline": "Air Cairo", "price_as_number": 200, "duration_seconds": 8100, "stops": 0, "buy_link": "https://example.com/1"},
            {"airline": "EgyptAir", "price_as_number": 150, "duration_seconds": 9000, "stops": 0, "buy_link": "https://example.com/2"},
            {"airline": "Turkish", "price_as_number": 260, "duration_seconds": 6000, "stops": 1, "buy_link": "https://example.com/3"},
        ]
        self.assertEqual(len(deduplicate_flights(flights)), 3)
        ranked = rank_flight_results(flights, limit=None)
        self.assertEqual(ranked["cheapest_flight"]["airline"], "EgyptAir")
        self.assertEqual(ranked["shortest_flight"]["airline"], "Turkish")

        direct_ranked = rank_flight_results(flights, limit=None, direct_only=True)
        self.assertEqual(direct_ranked["total_results"], 2)


class TestCachingAndDynamicConfig(unittest.TestCase):
    """Verify TTL cache, graceful 429 UI rendering, lazy imports, and dynamic key."""

    def test_ttl_cache_hits_and_skips_errors(self) -> None:
        import utils.flight_cache as flight_cache

        self.assertEqual(flight_cache.CACHE_MAX_ENTRIES, 256)
        flight_cache.clear_flight_search_cache()
        dep = _future_date(25)

        try:
            with patch.object(
                flight_cache,
                "search_oneway_flights",
                return_value=[{"price_as_number": 144}],
            ) as mock_ow:
                res1, cached1 = flight_cache.execute_flight_search(
                    trip_type="One-way",
                    from_airport="CAI",
                    to_airport="IST",
                    departure_date=dep,
                    currency="USD",
                )
                res2, cached2 = flight_cache.execute_flight_search(
                    trip_type="One-way",
                    from_airport="CAI",
                    to_airport="IST",
                    departure_date=dep,
                    currency="USD",
                )
                self.assertEqual(res1, [{"price_as_number": 144}])
                self.assertEqual(res2, [{"price_as_number": 144}])
                self.assertFalse(cached1)
                self.assertTrue(cached2)
                self.assertEqual(mock_ow.call_count, 1)

            flight_cache.clear_flight_search_cache()
            with patch.object(
                flight_cache,
                "search_oneway_flights",
                side_effect=[{"error": "Rate limit", "status_code": 429}, [{"price_as_number": 155}]],
            ) as mock_err:
                r_err, c_err = flight_cache.execute_flight_search(
                    trip_type="One-way", from_airport="CAI", to_airport="RUH", departure_date=dep
                )
                r_ok, c_ok = flight_cache.execute_flight_search(
                    trip_type="One-way", from_airport="CAI", to_airport="RUH", departure_date=dep
                )
                self.assertEqual(r_err["status_code"], 429)
                self.assertFalse(c_err)
                self.assertEqual(r_ok, [{"price_as_number": 155}])
                self.assertFalse(c_ok)
                self.assertEqual(mock_err.call_count, 2)
        finally:
            flight_cache.clear_flight_search_cache()

    def test_ui_renders_graceful_429(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["flight_search_result"] = {
            "error": "Flight search rate limit reached.",
            "error_code": "RATE_LIMITED",
            "status_code": 429,
        }
        at.session_state["flight_search_meta"] = {
            "trip_type": "One-way",
            "origin": "CAI",
            "destination": "RUH",
            "schedule": _future_date(20),
            "currency": "USD",
        }
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(any("rate limit" in w.value.lower() for w in at.warning))

    def test_rapidapi_key_loaded_dynamically_and_lazy_imports(self) -> None:
        self.assertFalse(hasattr(flight_tools_module, "RAPIDAPI_KEY"))
        with patch.dict(os.environ, {"RAPIDAPI_KEY": "key-alpha"}):
            self.assertEqual(flight_tools_module._get_request_headers()["x-rapidapi-key"], "key-alpha")
        with patch.dict(os.environ, {"RAPIDAPI_KEY": "key-beta"}):
            self.assertEqual(flight_tools_module._get_request_headers()["x-rapidapi-key"], "key-beta")

        cmd = [
            sys.executable,
            "-c",
            (
                "import sys, config, tools.flight_tools, tools.hotel_tools, utils.flight_cache; "
                "bad = [m for m in ('langchain', 'langgraph', 'langchain_ollama') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ]
        completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)

    @patch("langchain.agents.create_agent")
    def test_get_flight_agent_supports_injected_model(self, mock_create_agent: MagicMock) -> None:
        fake_model = MagicMock()
        mock_create_agent.return_value = "compiled-agent"
        self.assertEqual(get_flight_agent(model=fake_model), "compiled-agent")


if __name__ == "__main__":
    unittest.main()
