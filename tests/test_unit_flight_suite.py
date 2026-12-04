"""Comprehensive offline unit tests for Voyage AI core, services, tools, agents, and caching.

All external HTTP calls and LLM calls are mocked so this suite runs fast and
deterministically without consuming RapidAPI quota or requiring Ollama.
"""

from __future__ import annotations

import logging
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
from core.contracts import (
    AgentCapability,
    AgentRegistry,
    AgentRequest,
    AgentResponse,
    TravelAgent,
)
from core.errors import APIErrorCode, format_user_error_message, sanitize_api_error
from core.logging_config import (
    SecretRedactingFilter,
    configure_logging,
    generate_correlation_id,
)
from core.url_utils import extract_booking_url, is_valid_http_url
from core.validators import (
    normalize_currency,
    validate_airports,
    validate_date_range,
    validate_future_date,
    validate_month,
)
from services.flight_processing import deduplicate_flights, rank_flight_results
from tools.flight_tools import (
    CHEAPEST_DATES_ENDPOINT,
    ONEWAY_ENDPOINT,
    ONEWAY_MULTI_AIRPORT_ENDPOINT,
    ROUNDTRIP_ENDPOINT,
    ROUNDTRIP_MULTI_AIRPORT_ENDPOINT,
    search_cheapest_dates,
    search_oneway_flights,
    search_oneway_multi_airport,
    search_roundtrip_flights,
    search_roundtrip_multi_airport,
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
    """Verify strict urlparse-based HTTP/HTTPS URL validation and SSRF/phishing blocks."""

    def test_accepts_legitimate_airline_and_booking_urls(self) -> None:
        valid_urls = [
            "https://www.google.com/travel/flights?tfs=abc123",
            "https://www.egyptair.com/en/book/flight",
            "https://www.emirates.com/booking/confirm",
            "https://www.turkishairlines.com/en-int/flights/",
            "https://www.royalairmaroc.com/int-en",
            "https://www.lufthansa.com/de/en/homepage",
            "http://flights.example.com/book",
        ]
        for url in valid_urls:
            with self.subTest(url=url):
                self.assertTrue(is_valid_http_url(url))

    def test_rejects_loopback_private_link_local_credentials_and_bad_schemes(self) -> None:
        invalid_urls = [
            None,
            "",
            "   ",
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "ftp://example.com/file",
            "http:example.com",
            "https:///missing-host",
            "http://localhost",
            "http://localhost:8501/flights",
            "https://api.internal/flights",
            "http://127.0.0.1/admin",
            "https://[::1]/book",
            "http://10.0.0.1/internal",
            "http://172.16.0.5/internal",
            "http://192.168.1.10/router",
            "http://169.254.169.254/latest/meta-data/",
            "https://[fe80::1]/link-local",
            "https://[fc00::1]/private-v6",
            "http://0.0.0.0/unspecified",
            "https://user:pass@google.com/flights",
            "https://admin@emirates.com/book",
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
        # Prefer HTTPS over plain HTTP when both are present
        self.assertEqual(
            extract_booking_url(
                {
                    "buy_link": "http://airline.example.com/insecure",
                    "booking_url": "https://airline.example.com/secure",
                }
            ),
            "https://airline.example.com/secure",
        )
        self.assertIsNone(extract_booking_url({"buy_link": "javascript:void(0)"}))
        self.assertIsNone(extract_booking_url({"buy_link": "http://127.0.0.1/secret"}))
        self.assertIsNone(extract_booking_url({"buy_link": "https://user:pw@airline.com"}))


class TestUnifiedValidation(unittest.TestCase):
    """Verify core validators shared across tools and agents."""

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

        with self.assertRaises(ValueError):
            validate_date_range(d1, d1, allow_equal=False)

        self.assertEqual(
            validate_date_range(d1, d1, allow_equal=True),
            (d1, d1),
        )

    def test_month_rejects_past_and_accepts_current_or_future(self) -> None:
        today = date.today()
        current_month = today.strftime("%Y-%m")
        prev_month_date = today.replace(day=1) - timedelta(days=1)
        past_month = prev_month_date.strftime("%Y-%m")

        self.assertEqual(validate_month(current_month), current_month)
        self.assertEqual(validate_month(_future_month(3)), _future_month(3))

        for bad_month in ("2020-01", past_month, "2027-13", "2027/01", ""):
            with self.subTest(month=bad_month):
                with self.assertRaises(ValueError):
                    validate_month(bad_month)

    def test_airport_and_strict_currency_validation(self) -> None:
        self.assertEqual(validate_airports(" cai ", "from_airport"), "CAI")
        self.assertEqual(
            validate_airports(["cai", " hbe "], "from_airport"),
            ["CAI", "HBE"],
        )
        with self.assertRaises(ValueError):
            validate_airports("CA1", "from_airport")
        with self.assertRaises(ValueError):
            validate_airports([], "from_airport")

        self.assertEqual(normalize_currency(" egp "), "EGP")
        for bad_currency in ("invalid", "EURO", "US", "123", "", None):
            with self.subTest(currency=bad_currency):
                with self.assertRaises(ValueError):
                    normalize_currency(bad_currency)

        with self.assertRaises(ValueError):
            search_oneway_flights(_future_date(10), "CAI", "IST", currency="EURO")

        past = (date.today() - timedelta(days=2)).isoformat()
        tool_past = one_way_flight_search.invoke(
            {"departure_date": past, "from_airport": "CAI", "to_airport": "IST"}
        )
        self.assertIn("MISSING_INFORMATION", tool_past)

        tool_bad_curr = one_way_flight_search.invoke(
            {
                "departure_date": _future_date(10),
                "from_airport": "CAI",
                "to_airport": "IST",
                "currency": "INVALID",
            }
        )
        self.assertIn("MISSING_INFORMATION", tool_bad_curr)


class TestFiveFlightToolsMocked(unittest.TestCase):
    """Mocked unit tests covering all five RapidAPI flight search tools."""

    @patch("tools.flight_tools.requests.post")
    def test_search_oneway_flights(self, mock_post: MagicMock) -> None:
        dep = _future_date(20)
        mock_post.return_value = _mock_json_response([{"price_as_number": 150}])

        result = search_oneway_flights(dep, " cai ", " ist ", currency="usd")

        self.assertEqual(result, [{"price_as_number": 150}])
        called_url = mock_post.call_args.args[0]
        called_json = mock_post.call_args.kwargs["json"]
        self.assertTrue(called_url.endswith(ONEWAY_ENDPOINT))
        self.assertEqual(
            called_json,
            {
                "departure_date": dep,
                "from_airport": "CAI",
                "to_airport": "IST",
                "currency": "USD",
            },
        )

    @patch("tools.flight_tools.requests.post")
    def test_search_roundtrip_flights(self, mock_post: MagicMock) -> None:
        dep = _future_date(20)
        ret = _future_date(27)
        mock_post.return_value = _mock_json_response([{"total_price_as_number": 250}])

        result = search_roundtrip_flights(dep, ret, "cai", "cmn", currency="eur")

        self.assertEqual(result, [{"total_price_as_number": 250}])
        self.assertTrue(mock_post.call_args.args[0].endswith(ROUNDTRIP_ENDPOINT))
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "departure_date": dep,
                "return_date": ret,
                "from_airport": "CAI",
                "to_airport": "CMN",
                "currency": "EUR",
            },
        )

    @patch("tools.flight_tools.requests.post")
    def test_search_cheapest_dates_month_and_validation(
        self, mock_post: MagicMock
    ) -> None:
        target_month = _future_month(2)
        mock_post.return_value = _mock_json_response(
            {"currency": "USD", "dates": []}
        )

        result = search_cheapest_dates("jfk", "lax", month=target_month, nights=7)
        self.assertEqual(result, {"currency": "USD", "dates": []})
        self.assertTrue(mock_post.call_args.args[0].endswith(CHEAPEST_DATES_ENDPOINT))
        self.assertEqual(mock_post.call_args.kwargs["json"]["month"], target_month)

        with self.assertRaises(ValueError):
            search_cheapest_dates(
                "jfk",
                "lax",
                month=target_month,
                departure_date_from=_future_date(10),
                departure_date_to=_future_date(15),
            )
        with self.assertRaises(ValueError):
            search_cheapest_dates("jfk", "lax", departure_date_from=_future_date(10))

    @patch("tools.flight_tools.requests.post")
    def test_search_oneway_multi_airport(self, mock_post: MagicMock) -> None:
        dep = _future_date(35)
        mock_post.return_value = _mock_json_response([{"price_as_number": 91}])

        result = search_oneway_multi_airport(
            dep, ["cai", "hbe"], ["ist", "saw"], currency="usd"
        )
        self.assertEqual(result, [{"price_as_number": 91}])
        self.assertTrue(
            mock_post.call_args.args[0].endswith(ONEWAY_MULTI_AIRPORT_ENDPOINT)
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["from_airport"], ["CAI", "HBE"]
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["to_airport"], ["IST", "SAW"]
        )

    @patch("tools.flight_tools.requests.post")
    def test_search_roundtrip_multi_airport(self, mock_post: MagicMock) -> None:
        dep = _future_date(35)
        ret = _future_date(42)
        mock_post.return_value = _mock_json_response([{"total_price_as_number": 238}])

        result = search_roundtrip_multi_airport(
            dep, ret, ["ath", "tlv"], ["lhr", "cdg"]
        )
        self.assertEqual(result, [{"total_price_as_number": 238}])
        self.assertTrue(
            mock_post.call_args.args[0].endswith(ROUNDTRIP_MULTI_AIRPORT_ENDPOINT)
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["from_airport"], ["ATH", "TLV"]
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["to_airport"], ["LHR", "CDG"]
        )


class TestHTTPErrorsAndSanitization(unittest.TestCase):
    """Verify HTTP 429 handling, error taxonomy, and raw vendor error sanitization."""

    @patch("tools.flight_tools.requests.post")
    def test_http_429_is_sanitized_and_preserves_retry_after(
        self, mock_post: MagicMock
    ) -> None:
        vendor_body = (
            '{"message":"You have exceeded the MONTHLY quota for Requests on your '
            'current plan, BASIC. Upgrade at https://rapidapi.com/vendor"}'
        )
        mock_post.side_effect = _mock_http_error(
            429,
            body=vendor_body,
            headers={"Retry-After": "60"},
        )

        result = search_oneway_flights(_future_date(15), "CAI", "IST")
        self.assertEqual(result["error_code"], str(APIErrorCode.RATE_LIMITED))
        self.assertEqual(result["status_code"], 429)
        self.assertEqual(result["retry_after"], "60")
        self.assertNotIn("details", result)
        self.assertNotIn("BASIC", result["error"])
        self.assertIn("Retry after: 60s", format_user_error_message(result))

    @patch("tools.flight_tools.requests.post")
    def test_http_401_500_timeout_connection_and_bad_json(
        self, mock_post: MagicMock
    ) -> None:
        mock_post.side_effect = _mock_http_error(401, body="secret internal trace")
        r401 = search_oneway_flights(_future_date(15), "CAI", "IST")
        self.assertEqual(r401["error_code"], str(APIErrorCode.AUTH_ERROR))
        self.assertNotIn("secret internal trace", str(r401))

        mock_post.side_effect = _mock_http_error(503, body="upstream stacktrace")
        r503 = search_oneway_flights(_future_date(15), "CAI", "IST")
        self.assertEqual(r503["error_code"], str(APIErrorCode.UPSTREAM_ERROR))
        self.assertNotIn("upstream stacktrace", str(r503))

        mock_post.side_effect = requests.exceptions.Timeout()
        r_to = search_oneway_flights(_future_date(15), "CAI", "IST")
        self.assertEqual(r_to["error_code"], str(APIErrorCode.TIMEOUT))

        mock_post.side_effect = requests.exceptions.ConnectionError("dns failure")
        r_conn = search_oneway_flights(_future_date(15), "CAI", "IST")
        self.assertEqual(r_conn["error_code"], str(APIErrorCode.CONNECTION_ERROR))
        self.assertNotIn("dns failure", str(r_conn))

        bad_json_resp = MagicMock()
        bad_json_resp.raise_for_status.return_value = None
        bad_json_resp.json.side_effect = ValueError("No JSON")
        mock_post.side_effect = None
        mock_post.return_value = bad_json_resp
        r_json = search_oneway_flights(_future_date(15), "CAI", "IST")
        self.assertEqual(r_json["error_code"], str(APIErrorCode.INVALID_RESPONSE))

    def test_sanitize_api_error_strips_legacy_details(self) -> None:
        raw = {
            "error": "Flight API returned an HTTP error.",
            "status_code": 429,
            "details": '{"message":"secret vendor details"}',
        }
        sanitized = sanitize_api_error(raw)
        self.assertNotIn("details", sanitized)
        self.assertEqual(sanitized["error_code"], str(APIErrorCode.RATE_LIMITED))


class TestRankingAndDeduplication(unittest.TestCase):
    """Verify deterministic deduplication and ranking in services.flight_processing."""

    def test_deduplicates_and_ranks_oneway_and_roundtrip(self) -> None:
        flights = [
            {
                "airline": "Air Cairo",
                "price_as_number": 200,
                "duration_seconds": None,
                "stops": None,
                "buy_link": "https://www.google.com/travel/flights?tfs=dup",
            },
            {
                "airline": "Air Cairo",
                "price_as_number": 200,
                "duration_seconds": None,
                "stops": None,
                "buy_link": "https://www.google.com/travel/flights?tfs=dup",
            },
            {
                "airline": "EgyptAir",
                "price_as_number": 150,
                "duration_seconds": 8100,
                "stops": 0,
                "buy_link": "https://www.google.com/travel/flights?tfs=cheapest",
            },
            {
                "airline": "Turkish Airlines",
                "price_as_number": 260,
                "duration_seconds": 6000,
                "stops": 0,
                "buy_link": "https://www.google.com/travel/flights?tfs=shortest",
            },
        ]

        self.assertEqual(len(deduplicate_flights(flights)), 3)
        ranked_limited = rank_flight_results(flights, limit=2)
        self.assertEqual(ranked_limited["total_results"], 3)
        self.assertEqual(len(ranked_limited["top_options"]), 2)
        self.assertEqual(ranked_limited["cheapest_flight"]["airline"], "EgyptAir")
        self.assertEqual(ranked_limited["shortest_flight"]["airline"], "Turkish Airlines")

        ranked_all = rank_flight_results(flights, limit=None)
        self.assertEqual(len(ranked_all["top_options"]), 3)


class TestCachingAndUIIntegration(unittest.TestCase):
    """Verify Streamlit TTL caching, no-error-caching, and 429 UI rendering."""

    def test_ttl_cache_hits_and_skips_errors(self) -> None:
        import utils.flight_cache as flight_cache

        self.assertEqual(flight_cache.CACHE_MAX_ENTRIES, 256)
        self.assertEqual(
            flight_cache._cached_flight_search.cache_info().max_entries,
            256,
        ) if hasattr(flight_cache._cached_flight_search, "cache_info") else None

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
                    correlation_id="cid-first",
                )
                res2, cached2 = flight_cache.execute_flight_search(
                    trip_type="One-way",
                    from_airport="CAI",
                    to_airport="IST",
                    departure_date=dep,
                    currency="USD",
                    correlation_id="cid-second",
                )

                self.assertEqual(res1, [{"price_as_number": 144}])
                self.assertEqual(res2, [{"price_as_number": 144}])
                self.assertFalse(cached1)
                self.assertTrue(cached2)
                self.assertEqual(mock_ow.call_count, 1)

            # Error / 429 responses must NOT be cached
            flight_cache.clear_flight_search_cache()
            err_payload = {
                "error": "Rate limit reached",
                "error_code": "RATE_LIMITED",
                "status_code": 429,
            }
            with patch.object(
                flight_cache,
                "search_oneway_flights",
                side_effect=[err_payload, [{"price_as_number": 155}]],
            ) as mock_ow_err:
                r_err, c_err = flight_cache.execute_flight_search(
                    trip_type="One-way",
                    from_airport="CAI",
                    to_airport="RUH",
                    departure_date=dep,
                    currency="USD",
                )
                r_ok, c_ok = flight_cache.execute_flight_search(
                    trip_type="One-way",
                    from_airport="CAI",
                    to_airport="RUH",
                    departure_date=dep,
                    currency="USD",
                )

                self.assertEqual(r_err["status_code"], 429)
                self.assertFalse(c_err)
                self.assertEqual(r_ok, [{"price_as_number": 155}])
                self.assertFalse(c_ok)
                self.assertEqual(mock_ow_err.call_count, 2)
        finally:
            flight_cache.clear_flight_search_cache()

    def test_ui_renders_graceful_429_without_raw_vendor_details(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["search_result"] = {
            "error": "Raw message",
            "status_code": 429,
            "details": '{"message":"SECRET_VENDOR_PLAN_BASIC"}',
        }
        at.session_state["search_meta"] = {
            "trip_type": "One-way",
            "origin": "CAI",
            "destination": "RUH",
            "schedule": _future_date(20),
            "currency": "USD",
            "from_cache": False,
        }
        at.run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.warning), 1)
        warning_text = at.warning[0].value
        self.assertIn("rate limit", warning_text.lower())
        self.assertNotIn("SECRET_VENDOR_PLAN_BASIC", warning_text)


class TestMultiAgentContractsAndIsolation(unittest.TestCase):
    """Verify multi-agent contracts, FlightAgent independence, and lazy imports."""

    def test_lazy_imports_avoid_langchain_and_ollama(self) -> None:
        cmd = [
            sys.executable,
            "-c",
            (
                "import sys, config, core, services.flight_processing, tools.flight_tools; "
                "bad = [m for m in ('langchain', 'langgraph', 'langchain_ollama') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ]
        completed = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"Unexpected eager imports: {completed.stdout} {completed.stderr}",
        )

    def test_agent_registry_and_flight_agent_execute_without_ollama(self) -> None:
        fake_ow = MagicMock(
            return_value=[
                {
                    "airline": "EgyptAir",
                    "price_as_number": 180,
                    "duration_seconds": 7200,
                    "stops": 0,
                    "buy_link": "https://www.google.com/travel/flights?tfs=ok",
                }
            ]
        )
        agent = FlightAgent(tool_map={"one_way": fake_ow})
        self.assertIsInstance(agent, TravelAgent)

        registry = AgentRegistry()
        registry.register(agent)
        self.assertIs(registry.get("flight_agent"), agent)
        self.assertEqual(registry.get_by_domain("flight"), [agent])
        self.assertEqual(len(registry.list_capabilities()), 1)

        dep = _future_date(15)
        response = agent.execute(
            AgentRequest(
                action="one_way",
                parameters={
                    "departure_date": dep,
                    "from_airport": "CAI",
                    "to_airport": "IST",
                },
                correlation_id="req-999",
            )
        )
        self.assertIsInstance(response, AgentResponse)
        self.assertTrue(response.success)
        self.assertEqual(response.data["total_results"], 1)
        self.assertEqual(response.metadata["correlation_id"], "req-999")

        bad_currency = agent.execute(
            AgentRequest(
                action="one_way",
                parameters={
                    "departure_date": dep,
                    "from_airport": "CAI",
                    "to_airport": "IST",
                    "currency": "EURO",
                },
            )
        )
        self.assertFalse(bad_currency.success)
        self.assertEqual(bad_currency.error_code, "VALIDATION_ERROR")
        self.assertTrue(bad_currency.metadata.get("correlation_id"))

        bad_action = agent.execute(AgentRequest(action="hotel_search"))
        self.assertFalse(bad_action.success)
        self.assertEqual(bad_action.error_code, "UNSUPPORTED_ACTION")
        self.assertTrue(bad_action.metadata.get("correlation_id"))

    @patch("langchain.agents.create_agent")
    def test_get_flight_agent_supports_injected_model(
        self, mock_create_agent: MagicMock
    ) -> None:
        fake_model = MagicMock()
        mock_create_agent.return_value = "compiled-agent"

        compiled = get_flight_agent(model=fake_model)
        self.assertEqual(compiled, "compiled-agent")
        self.assertIs(mock_create_agent.call_args.kwargs["model"], fake_model)

    def test_registry_allows_future_domain_agents(self) -> None:
        class DummyHotelAgent:
            @property
            def capability(self) -> AgentCapability:
                return AgentCapability(
                    name="hotel_agent",
                    domain="hotel",
                    description="Future hotel agent",
                    supported_actions=("search_hotels",),
                )

            def execute(self, request: AgentRequest) -> AgentResponse:
                return AgentResponse(agent_name="hotel_agent", success=True)

        registry = AgentRegistry()
        registry.register(FlightAgent())
        registry.register(DummyHotelAgent())
        self.assertEqual(len(registry.list_capabilities()), 2)
        self.assertEqual(len(registry.get_by_domain("hotel")), 1)


class TestDynamicConfigAndLogging(unittest.TestCase):
    """Verify dynamic RAPIDAPI_KEY loading, correlation_id isolation, and logging."""

    def test_rapidapi_key_is_loaded_dynamically_without_module_caching(self) -> None:
        self.assertFalse(hasattr(flight_tools_module, "RAPIDAPI_KEY"))

        with patch.dict(os.environ, {"RAPIDAPI_KEY": "dynamic-key-alpha"}):
            h1 = flight_tools_module._get_request_headers()
            self.assertEqual(h1["x-rapidapi-key"], "dynamic-key-alpha")

        with patch.dict(os.environ, {"RAPIDAPI_KEY": "dynamic-key-beta"}):
            h2 = flight_tools_module._get_request_headers()
            self.assertEqual(h2["x-rapidapi-key"], "dynamic-key-beta")

        with patch.dict(os.environ, {"RAPIDAPI_KEY": ""}):
            with self.assertRaises(ValueError):
                flight_tools_module._get_request_headers()

    @patch("tools.flight_tools.requests.post")
    def test_correlation_id_not_sent_in_rapidapi_payload(
        self, mock_post: MagicMock
    ) -> None:
        mock_post.return_value = _mock_json_response([{"price_as_number": 120}])
        dep = _future_date(20)

        search_oneway_flights(
            dep, "CAI", "IST", currency="USD", correlation_id="trace-123"
        )
        sent_json = mock_post.call_args.kwargs["json"]
        self.assertNotIn("correlation_id", sent_json)

    def test_logging_configuration_is_idempotent_and_redacts_secrets(self) -> None:
        configure_logging(logging.INFO)
        configure_logging(logging.INFO)

        root = logging.getLogger()
        voyage_handlers = [
            h for h in root.handlers if getattr(h, "_voyage_configured", False)
        ]
        self.assertEqual(len(voyage_handlers), 1)
        fmt = voyage_handlers[0].formatter._fmt
        self.assertIn("%(asctime)s", fmt)
        self.assertIn("%(levelname)s", fmt)

        secret_value = "super-secret-rapidapi-token-98765"
        with patch.dict(os.environ, {"RAPIDAPI_KEY": secret_value}):
            filt = SecretRedactingFilter()
            record = logging.LogRecord(
                name="test.logger",
                level=logging.WARNING,
                pathname=__file__,
                lineno=1,
                msg="Error occurred using key %s",
                args=(secret_value,),
                exc_info=None,
            )
            self.assertTrue(filt.filter(record))
            self.assertNotIn(secret_value, record.getMessage())
            self.assertIn("[REDACTED]", record.getMessage())

        cid = generate_correlation_id()
        self.assertEqual(len(cid), 12)


if __name__ == "__main__":
    unittest.main()
