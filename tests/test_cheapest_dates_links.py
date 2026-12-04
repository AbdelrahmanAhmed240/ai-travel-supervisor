"""Unit tests for Cheapest Dates booking link handling and flight search flows.

Uses mocked API responses so tests run fast and deterministically without
consuming RapidAPI quota.
"""

from __future__ import annotations

import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from core.url_utils import extract_booking_url
from services.flight_processing import (
    normalize_cheapest_dates_results,
    rank_flight_results,
)
from tools.flight_tools import (
    search_cheapest_dates,
    search_oneway_flights,
    search_roundtrip_flights,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _future_date(days_ahead: int) -> str:
    return (date.today() + timedelta(days=days_ahead)).isoformat()


def _future_month(months_ahead: int = 2) -> str:
    today = date.today()
    month = today.month + months_ahead
    year = today.year + (month - 1) // 12
    month = ((month - 1) % 12) + 1
    return f"{year:04d}-{month:02d}"


class TestCheapestDatesBookingLinks(unittest.TestCase):
    """Verify booking URL extraction, isolation per date, and UI rendering."""

    def test_preserves_direct_and_nested_booking_urls(self) -> None:
        d1_dep, d1_ret = _future_date(30), _future_date(37)
        d2_dep, d2_ret = _future_date(36), _future_date(43)

        raw_response = {
            "from_airport": "JFK",
            "to_airport": "LAX",
            "currency": "USD",
            "cheapest": {
                "departure_date": d2_dep,
                "return_date": d2_ret,
                "price": 294.0,
                "buy_link": "https://www.google.com/travel/flights?tfs=date_2",
            },
            "dates": [
                {
                    "departure_date": d1_dep,
                    "return_date": d1_ret,
                    "price": 347.0,
                    "flight": {
                        "buy_link": "https://www.google.com/travel/flights?tfs=nested_1",
                    },
                },
                {
                    "departure_date": d2_dep,
                    "return_date": d2_ret,
                    "price": 294.0,
                    "buy_link": "https://www.google.com/travel/flights?tfs=date_2",
                },
            ],
        }

        normalized = normalize_cheapest_dates_results(raw_response)

        self.assertEqual(normalized["dates_with_price"], 2)
        self.assertEqual(
            normalized["cheapest"]["buy_link"],
            "https://www.google.com/travel/flights?tfs=date_2",
        )
        self.assertEqual(normalized["dates"][0]["departure_date"], d2_dep)
        self.assertEqual(
            normalized["dates"][0]["buy_link"],
            "https://www.google.com/travel/flights?tfs=date_2",
        )
        self.assertEqual(normalized["dates"][1]["departure_date"], d1_dep)
        self.assertEqual(
            normalized["dates"][1]["buy_link"],
            "https://www.google.com/travel/flights?tfs=nested_1",
        )

    def test_urls_are_not_mixed_between_dates_and_missing_urls_stay_none(self) -> None:
        d1, d2, d3 = _future_date(20), _future_date(21), _future_date(22)
        raw_response = {
            "currency": "USD",
            "cheapest": {
                "departure_date": d1,
                "price": 210.0,
            },
            "dates": [
                {
                    "departure_date": d1,
                    "price": 210.0,
                },
                {
                    "departure_date": d2,
                    "price": 250.0,
                    "buy_link": "https://www.google.com/travel/flights?tfs=only_d2",
                },
                {
                    "departure_date": d3,
                    "price": 275.0,
                    "buy_link": "",
                },
            ],
        }

        normalized = normalize_cheapest_dates_results(raw_response)

        self.assertIsNone(normalized["cheapest"]["buy_link"])
        self.assertIsNone(normalized["dates"][0]["buy_link"])
        self.assertEqual(
            normalized["dates"][1]["buy_link"],
            "https://www.google.com/travel/flights?tfs=only_d2",
        )
        self.assertIsNone(normalized["dates"][2]["buy_link"])

    def test_extract_booking_url_rejects_non_http_values(self) -> None:
        self.assertIsNone(extract_booking_url({"buy_link": "javascript:alert(1)"}))
        self.assertIsNone(extract_booking_url({"buy_link": ""}))
        self.assertIsNone(extract_booking_url({}))
        self.assertEqual(
            extract_booking_url({"buy_link": "https://example.com/flight?id=1"}),
            "https://example.com/flight?id=1",
        )

    def test_ui_displays_corresponding_urls_and_handles_missing_gracefully(self) -> None:
        d1_dep, d1_ret = _future_date(30), _future_date(37)
        d2_dep, d2_ret = _future_date(31), _future_date(38)
        month = _future_month(1)

        raw_response = {
            "currency": "USD",
            "cheapest": {
                "departure_date": d1_dep,
                "return_date": d1_ret,
                "price": 294.0,
                "buy_link": "https://www.google.com/travel/flights?tfs=exact_d1",
            },
            "dates": [
                {
                    "departure_date": d1_dep,
                    "return_date": d1_ret,
                    "price": 294.0,
                    "buy_link": "https://www.google.com/travel/flights?tfs=exact_d1",
                },
                {
                    "departure_date": d2_dep,
                    "return_date": d2_ret,
                    "price": 320.0,
                },
            ],
        }

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["search_result"] = raw_response
        at.session_state["search_meta"] = {
            "trip_type": "Cheapest dates",
            "origin": "JFK",
            "destination": "LAX",
            "schedule": f"Month: {month}",
            "currency": "USD",
        }
        at.run()

        self.assertFalse(at.exception)
        rendered = "\n".join(md.value for md in at.markdown)

        self.assertIn("https://www.google.com/travel/flights?tfs=exact_d1", rendered)
        self.assertIn("View / Book Flight", rendered)
        self.assertIn(d2_dep, rendered)
        self.assertIn("USD 320.0", rendered)
        self.assertIn("Booking link unavailable", rendered)

    def test_ui_handles_real_calendar_response_without_any_booking_links(self) -> None:
        d1_dep, d1_ret = _future_date(30), _future_date(37)
        d2_dep, d2_ret = _future_date(15), _future_date(22)
        month = _future_month(1)

        raw_response = {
            "from_airport": "JFK",
            "to_airport": "LAX",
            "trip_type": "roundtrip",
            "nights": 7,
            "currency": "USD",
            "cheapest": {
                "departure_date": d1_dep,
                "return_date": d1_ret,
                "price": 294.0,
            },
            "dates": [
                {
                    "departure_date": d1_dep,
                    "return_date": d1_ret,
                    "price": 294.0,
                },
                {
                    "departure_date": d2_dep,
                    "return_date": d2_ret,
                    "price": 433.0,
                },
            ],
        }

        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["search_result"] = raw_response
        at.session_state["search_meta"] = {
            "trip_type": "Cheapest dates",
            "origin": "JFK",
            "destination": "LAX",
            "schedule": f"Month: {month}",
            "currency": "USD",
        }
        at.run()

        self.assertFalse(at.exception)
        rendered = "\n".join(md.value for md in at.markdown)
        self.assertIn(d1_dep, rendered)
        self.assertIn(d2_dep, rendered)
        self.assertIn("Booking link unavailable", rendered)
        self.assertNotIn("https://www.google.com/travel/flights", rendered)


class TestExistingFlightSearchesPreserved(unittest.TestCase):
    """Verify one-way, round-trip, and cheapest-dates tool calls stay intact."""

    @patch("tools.flight_tools.requests.post")
    def test_oneway_roundtrip_and_cheapest_dates_mocked_requests(
        self,
        mock_post: MagicMock,
    ) -> None:
        dep = _future_date(30)
        ret = _future_date(37)
        month = _future_month(2)

        oneway_resp = MagicMock()
        oneway_resp.raise_for_status.return_value = None
        oneway_resp.json.return_value = [
            {
                "airline": "Air Cairo",
                "from_airport": "Cairo (CAI)",
                "to_airport": "Istanbul (IST)",
                "price": "$144",
                "price_as_number": 144,
                "duration": "2 hr 15 min",
                "duration_seconds": 8100,
                "stops": 0,
                "buy_link": "https://www.google.com/travel/flights?tfs=ow1",
            }
        ]
        mock_post.return_value = oneway_resp

        ow = search_oneway_flights(dep, "cai", "ist", currency="usd")
        ranked_ow = rank_flight_results(ow, limit=None)
        self.assertEqual(
            ranked_ow["cheapest_flight"]["buy_link"],
            "https://www.google.com/travel/flights?tfs=ow1",
        )

        rt_resp = MagicMock()
        rt_resp.raise_for_status.return_value = None
        rt_resp.json.return_value = [
            {
                "from_airport": "Cairo (CAI)",
                "to_airport": "Istanbul (IST)",
                "total_price": "$252",
                "total_price_as_number": 252,
                "total_duration_seconds": 17100,
                "total_stops": 0,
                "departure_flight_airline": "EgyptAir",
                "return_flight_airline": "EgyptAir",
                "buy_link": "https://www.google.com/travel/flights?tfs=rt1",
            }
        ]
        mock_post.return_value = rt_resp

        rt = search_roundtrip_flights(dep, ret, "cai", "ist")
        ranked_rt = rank_flight_results(rt, limit=None)
        self.assertEqual(
            ranked_rt["cheapest_flight"]["buy_link"],
            "https://www.google.com/travel/flights?tfs=rt1",
        )

        cd_resp = MagicMock()
        cd_resp.raise_for_status.return_value = None
        cd_resp.json.return_value = {
            "currency": "USD",
            "cheapest": {"departure_date": dep, "price": 294.0},
            "dates": [{"departure_date": dep, "price": 294.0}],
        }
        mock_post.return_value = cd_resp

        cd = search_cheapest_dates("jfk", "lax", month=month)
        self.assertEqual(cd["cheapest"]["price"], 294.0)


if __name__ == "__main__":
    unittest.main()
