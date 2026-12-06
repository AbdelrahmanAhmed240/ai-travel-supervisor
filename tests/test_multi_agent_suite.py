"""Comprehensive offline tests for Multi-Agent Flight, Hotel (Nuitée), Supervisor & UI."""

from __future__ import annotations

import os
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from streamlit.testing.v1 import AppTest

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.flight_agent import FlightAgent, get_flight_agent
from agents.hotel_agent import HotelAgent, get_hotel_agent
from supervisor.travel_supervisor import (
    SUPERVISOR_PROMPT,
    ask_supervisor,
    get_travel_supervisor,
)
from tools.flight_tools import search_oneway_flights
from tools.hotel_tools import build_hotel_rates_payload, parse_hotel_rates_response, search_hotel_rates

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _future_date(days: int = 30) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _sample_nuitee_response() -> dict:
    return {
        "sandbox": True,
        "hotels": [
            {
                "id": "lp100",
                "name": "Grand London Hotel",
                "main_photo": "https://static.example.com/grand.jpg",
                "address": "10 Baker Street",
                "country_code": "GB",
                "city_name": "London",
                "rating": 9.2,
                "stars": 5,
                "review_count": 1200,
            },
            {
                "id": "lp200",
                "name": "Budget Stay London",
                "main_photo": "https://static.example.com/budget.jpg",
                "address": "22 King's Cross",
                "country_code": "GB",
                "city_name": "London",
                "rating": 7.8,
                "stars": 3,
                "review_count": 410,
            },
        ],
        "data": [
            {
                "hotelId": "lp100",
                "roomTypes": [
                    {
                        "roomTypeId": "rt1",
                        "offerId": "offer-100",
                        "offerRetailRate": {"amount": 520.0, "currency": "USD"},
                        "rates": [
                            {
                                "rateId": "rate-100",
                                "name": "Deluxe King Room",
                                "boardType": "BB",
                                "boardName": "Bed and Breakfast",
                                "retailRate": {
                                    "total": [{"amount": 520.0, "currency": "USD"}],
                                    "taxesAndFees": [{"included": True}],
                                },
                                "cancellationPolicies": {
                                    "refundableTag": "RFN",
                                    "cancelPolicyInfos": [{"cancelTime": "2027-01-10 23:59:00"}],
                                },
                            }
                        ],
                    }
                ],
            },
            {
                "hotelId": "lp200",
                "roomTypes": [
                    {
                        "roomTypeId": "rt2",
                        "offerId": "offer-200",
                        "offerRetailRate": {"amount": 210.0, "currency": "USD"},
                        "rates": [
                            {
                                "rateId": "rate-200",
                                "name": "Standard Double",
                                "boardType": "RO",
                                "boardName": "Room Only",
                                "retailRate": {
                                    "total": [{"amount": 210.0, "currency": "USD"}],
                                    "taxesAndFees": [{"included": False}],
                                },
                                "cancellationPolicies": {
                                    "refundableTag": "NRFN",
                                    "cancelPolicyInfos": [],
                                },
                            }
                        ],
                    }
                ],
            },
        ],
    }


def _sample_flight_response() -> list[dict]:
    return [
        {
            "airline": "EgyptAir",
            "from_airport": "Cairo (CAI)",
            "to_airport": "London (LHR)",
            "price": "$420",
            "price_as_number": 420,
            "duration": "5 hr 15 min",
            "duration_seconds": 18900,
            "stops": 0,
            "departure_description": "9:00 AM",
            "arrival_description": "2:15 PM",
            "buy_link": "https://www.google.com/travel/flights?tfs=ms123",
        },
        {
            "airline": "Budget Air",
            "from_airport": "Cairo (CAI)",
            "to_airport": "London (LHR)",
            "price": "$310",
            "price_as_number": 310,
            "duration": "8 hr 40 min",
            "duration_seconds": 31200,
            "stops": 1,
            "departure_description": "4:00 AM",
            "arrival_description": "12:40 PM",
            "buy_link": "https://www.google.com/travel/flights?tfs=ba456",
        },
    ]


class TestHotelToolsAndProcessing(unittest.TestCase):
    """Test Nuitée request building, response parsing, errors, and fallbacks."""

    def test_build_hotel_rates_payload_occupancies_and_filters(self) -> None:
        checkin, checkout = _future_date(30), _future_date(33)
        payload = build_hotel_rates_payload(
            checkin=checkin,
            checkout=checkout,
            city_name="London",
            country_code="gb",
            adults=2,
            children_ages=[6, 11],
            rooms=2,
            currency="eur",
            guest_nationality="eg",
            refundable_only=True,
            session_id="sess-1",
        )
        self.assertEqual(payload["cityName"], "London")
        self.assertEqual(payload["countryCode"], "GB")
        self.assertEqual(payload["currency"], "EUR")
        self.assertEqual(payload["guestNationality"], "EG")
        self.assertEqual(
            payload["occupancies"],
            [{"rooms": 2, "adults": 2, "children": [6, 11]}],
        )
        self.assertTrue(payload["refundableRatesOnly"])
        self.assertEqual(payload["sessionId"], "sess-1")

        # Documented restriction: iataCode cannot combine with aiSearch
        with self.assertRaises(ValueError):
            build_hotel_rates_payload(
                checkin=checkin,
                checkout=checkout,
                iata_code="LON",
                ai_search="near city center",
            )

    def test_parse_hotel_rates_response_filters_and_sorting(self) -> None:
        raw = _sample_nuitee_response()
        parsed = parse_hotel_rates_response(raw, sort_by="cheapest")
        self.assertEqual(parsed["total_results"], 2)
        self.assertEqual(parsed["cheapest_hotel"]["name"], "Budget Stay London")
        self.assertEqual(parsed["highest_rated_hotel"]["name"], "Grand London Hotel")
        self.assertEqual(parsed["hotels"][0]["best_price"], 210.0)
        self.assertFalse(parsed["hotels"][0]["refundable"])

        # Refundable + meal plan filter
        ref_only = parse_hotel_rates_response(raw, refundable_only=True, meal_plan="breakfast")
        self.assertEqual(ref_only["total_results"], 1)
        self.assertEqual(ref_only["hotels"][0]["name"], "Grand London Hotel")
        self.assertTrue(ref_only["hotels"][0]["refundable"])

        # Budget filter
        under_300 = parse_hotel_rates_response(raw, max_budget=300.0)
        self.assertEqual(under_300["total_results"], 1)
        self.assertEqual(under_300["hotels"][0]["name"], "Budget Stay London")

    @patch("tools.hotel_tools.requests.post")
    def test_hotel_error_handling_and_fallback_behavior(self, mock_post: MagicMock) -> None:
        checkin, checkout = _future_date(30), _future_date(32)

        # Auth error (401) must NOT trigger fallback even if configured
        resp_401 = MagicMock(status_code=401, text="Unauthorized")
        mock_post.side_effect = requests.exceptions.HTTPError(response=resp_401)
        with patch.dict(os.environ, {"NUITEE_API_KEY": "bad-key", "HOTEL_FALLBACK_URL": "https://fb.example.com"}):
            res_401 = search_hotel_rates(checkin=checkin, checkout=checkout, city_name="London", country_code="GB")
        self.assertEqual(res_401["error_code"], "AUTH_ERROR")
        self.assertEqual(mock_post.call_count, 1)

        # Empty fallback on temporary outage (503) returns clear fallback_note
        mock_post.reset_mock()
        resp_503 = MagicMock(status_code=503, text="Down")
        mock_post.side_effect = requests.exceptions.HTTPError(response=resp_503)
        with patch.dict(os.environ, {"NUITEE_API_KEY": "ok-key", "HOTEL_FALLBACK_URL": ""}):
            res_503 = search_hotel_rates(checkin=checkin, checkout=checkout, city_name="London", country_code="GB")
        self.assertEqual(res_503["error_code"], "UPSTREAM_ERROR")
        self.assertIn("not configured", res_503["fallback_note"])

        # Configured fallback IS called on 503 outage
        mock_post.reset_mock()
        fb_ok = MagicMock(status_code=200)
        fb_ok.raise_for_status.return_value = None
        fb_ok.json.return_value = _sample_nuitee_response()
        mock_post.side_effect = [requests.exceptions.HTTPError(response=resp_503), fb_ok]
        with patch.dict(os.environ, {"NUITEE_API_KEY": "ok-key", "HOTEL_FALLBACK_URL": "https://fb.example.com"}):
            res_fb = search_hotel_rates(checkin=checkin, checkout=checkout, city_name="London", country_code="GB")
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(len(res_fb["hotels"]), 2)

    @patch("tools.flight_tools.requests.post")
    def test_flight_fallback_configured_and_empty(self, mock_post: MagicMock) -> None:
        dep = _future_date(25)
        resp_503 = MagicMock(status_code=503)
        mock_post.side_effect = requests.exceptions.HTTPError(response=resp_503)

        with patch.dict(os.environ, {"RAPIDAPI_KEY": "ok-key", "FLIGHT_FALLBACK_URL": ""}):
            r_no_fb = search_oneway_flights(dep, "CAI", "LHR")
        self.assertIn("not configured", r_no_fb["fallback_note"])

        mock_post.reset_mock()
        fb_ok = MagicMock()
        fb_ok.raise_for_status.return_value = None
        fb_ok.json.return_value = _sample_flight_response()
        mock_post.side_effect = [requests.exceptions.HTTPError(response=resp_503), fb_ok]
        with patch.dict(os.environ, {"RAPIDAPI_KEY": "ok-key", "FLIGHT_FALLBACK_URL": "https://fb-flights.example.com"}):
            r_fb = search_oneway_flights(dep, "CAI", "LHR")
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(len(r_fb), 2)


class _ScriptedSupervisorModel(BaseChatModel):
    """Minimal scripted chat model testing `create_supervisor` routing & memory."""

    flight_reply: str = "EgyptAir one-way CAI->LHR USD 320"
    hotel_reply: str = "Budget Stay London USD 210"
    seen_message_counts: list[int] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        sys_text = str(getattr(messages[0], "content", ""))
        if "Flight Search Specialist" in sys_text:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=self.flight_reply))]
            )
        if "Hotel Search Specialist" in sys_text:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=self.hotel_reply))]
            )

        self.seen_message_counts.append(len(messages))
        last_human_idx = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1,
        )
        last_human = (
            str(messages[last_human_idx].content) if last_human_idx >= 0 else ""
        )
        last_human_lower = last_human.lower()
        turn_msgs = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages
        agent_outputs: dict[str, str] = {}
        combined_output: str | None = None
        for m in turn_msgs:
            if (
                isinstance(m, AIMessage)
                and getattr(m, "name", "") in {"flight_agent", "hotel_agent"}
                and not (getattr(m, "response_metadata", None) or {}).get("__is_handoff_back")
            ):
                text = str(getattr(m, "content", ""))
                if "<content>" in text and "</content>" in text:
                    text = text.split("<content>", 1)[1].rsplit("</content>", 1)[0]
                agent_outputs[getattr(m, "name", "")] = text
            elif isinstance(m, ToolMessage) and getattr(m, "name", "") == "transfer_to_flight_and_hotel_agents":
                combined_output = str(getattr(m, "content", ""))

        is_memory_followup = (
            "earlier" in last_human_lower
            or "what trip" in last_human_lower
            or "cheapest" in last_human_lower
        )
        wants_flight = (
            ("flight" in last_human_lower or "plan a trip" in last_human_lower)
            and not is_memory_followup
        )
        wants_hotel = (
            ("hotel" in last_human_lower or "plan a trip" in last_human_lower)
            and not is_memory_followup
        )

        if wants_flight and wants_hotel:
            if combined_output is None:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "transfer_to_flight_and_hotel_agents",
                                        "args": {
                                            "flight_task": last_human,
                                            "hotel_task": last_human,
                                        },
                                        "id": "call_both",
                                    }
                                ],
                            )
                        )
                    ]
                )
            reply = combined_output
        elif wants_flight:
            if "flight_agent" not in agent_outputs:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "transfer_to_flight_agent",
                                        "args": {},
                                        "id": "call_flight",
                                    }
                                ],
                            )
                        )
                    ]
                )
            reply = f"Flight result: {agent_outputs['flight_agent']}"
        elif wants_hotel:
            if "hotel_agent" not in agent_outputs:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "transfer_to_hotel_agent",
                                        "args": {},
                                        "id": "call_hotel",
                                    }
                                ],
                            )
                        )
                    ]
                )
            reply = f"Hotel result: {agent_outputs['hotel_agent']}"
        elif is_memory_followup:
            prior_ai = []
            for m in messages[:last_human_idx]:
                if (
                    isinstance(m, AIMessage)
                    and getattr(m, "content", "")
                    and not (getattr(m, "response_metadata", None) or {}).get("__is_handoff_back")
                ):
                    text = str(getattr(m, "content", ""))
                    if "<content>" in text and "</content>" in text:
                        text = text.split("<content>", 1)[1].rsplit("</content>", 1)[0]
                    prior_ai.append(text)
            reply = (
                f"From earlier in this thread: {' || '.join(prior_ai)}"
                if prior_ai
                else "No prior trip details found in this conversation."
            )
        else:
            reply = "How can I help plan your trip?"

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


class TestAgentsAndSupervisorRouting(unittest.TestCase):
    """Test direct FlightAgent, HotelAgent, and `create_supervisor` routing & memory."""

    def test_direct_flight_and_hotel_agents(self) -> None:
        dep = _future_date(20)
        fa = FlightAgent(tool_map={"one_way": lambda **kw: _sample_flight_response()})
        f_res = fa.search(
            from_airport="CAI",
            to_airport="LHR",
            departure_date=dep,
            direct_only=True,
        )
        self.assertTrue(f_res["success"])
        self.assertEqual(f_res["data"]["total_results"], 1)
        self.assertEqual(f_res["data"]["cheapest_flight"]["airline"], "EgyptAir")

        checkin, checkout = _future_date(20), _future_date(24)
        ha = HotelAgent(search_fn=lambda **kw: _sample_nuitee_response())
        h_res = ha.search(
            checkin=checkin,
            checkout=checkout,
            city_name="London",
            country_code="GB",
        )
        self.assertTrue(h_res["success"])
        self.assertEqual(h_res["data"]["total_results"], 2)
        self.assertIn("Budget Stay London", h_res["summary"])

    def _run_with_scripted_supervisor(
        self,
        callback,
        *,
        flight_reply: str = "EgyptAir one-way CAI->LHR USD 320",
        hotel_reply: str = "Budget Stay London USD 210",
    ):
        import supervisor.travel_supervisor as ts

        model = _ScriptedSupervisorModel(flight_reply=flight_reply, hotel_reply=hotel_reply)
        f_agent = get_flight_agent(model=model)
        h_agent = get_hotel_agent(model=model)
        self.assertEqual(f_agent.name, "flight_agent")
        self.assertEqual(h_agent.name, "hotel_agent")

        ts._supervisor_app = None
        try:
            with patch.object(ts, "get_model", return_value=model), \
                 patch.object(ts, "flight_agent", f_agent), \
                 patch.object(ts, "hotel_agent", h_agent):
                return callback(ts)
        finally:
            ts._supervisor_app = None

    def _executed_handoffs(self, sup_app, thread_id: str) -> list[str]:
        msgs = sup_app.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
        ran = []
        for m in msgs:
            if (
                isinstance(m, AIMessage)
                and getattr(m, "name", "") in {"flight_agent", "hotel_agent"}
                and not (getattr(m, "response_metadata", None) or {}).get("__is_handoff_back")
            ):
                ran.append(getattr(m, "name", ""))
            elif isinstance(m, ToolMessage) and getattr(m, "name", "") == "transfer_to_flight_and_hotel_agents":
                ran.append("transfer_to_flight_and_hotel_agents")
        return ran

    def test_supervisor_single_agent_routing_and_memory_isolation(self) -> None:
        dep = _future_date(30)
        self.assertIn("flight_agent", SUPERVISOR_PROMPT)
        self.assertIn("hotel_agent", SUPERVISOR_PROMPT)

        def _assertions(ts):
            sup_app = get_travel_supervisor()
            self.assertIs(get_travel_supervisor(), sup_app)

            # 1. Flight-only request -> only flight_agent runs
            r_flight = ask_supervisor(
                f"Find flights from Cairo to London on {dep}.",
                thread_id="thread_flight_only",
            )
            self.assertIn("EgyptAir", r_flight)
            self.assertEqual(self._executed_handoffs(sup_app, "thread_flight_only"), ["flight_agent"])

            # 2. Hotel-only request -> only hotel_agent runs
            r_hotel = ask_supervisor("Find hotels in London.", thread_id="thread_hotel_only")
            self.assertIn("Budget Stay London", r_hotel)
            self.assertEqual(self._executed_handoffs(sup_app, "thread_hotel_only"), ["hotel_agent"])

            # 7. Follow-up question on the same thread preserves checkpointer memory
            r_followup = ask_supervisor("What did you find earlier?", thread_id="thread_flight_only")
            self.assertIn("EgyptAir", r_followup)
            self.assertNotIn("Budget Stay London", r_followup)

            # 8. Separate thread isolation: fresh thread has zero history from prior threads
            r_isolated = ask_supervisor("What trip did we discuss earlier?", thread_id="thread_isolated")
            self.assertIn("No prior trip details", r_isolated)
            self.assertNotIn("EgyptAir", r_isolated)
            self.assertNotIn("Budget Stay London", r_isolated)

        self._run_with_scripted_supervisor(_assertions)

    def test_supervisor_combined_request_and_failure_isolation(self) -> None:
        dep, ret = _future_date(30), _future_date(35)

        # 3. Combined flight + hotel request -> combined tool invokes BOTH specialists
        def _both_ok(_ts):
            sup_app = get_travel_supervisor()
            r_both = ask_supervisor(
                f"Plan a trip from Cairo to London from {dep} to {ret} for 2 adults.",
                thread_id="comb_ok",
            )
            self.assertEqual(
                self._executed_handoffs(sup_app, "comb_ok"),
                ["transfer_to_flight_and_hotel_agents"],
            )
            self.assertIn("EgyptAir", r_both)
            self.assertIn("Budget Stay London", r_both)

        self._run_with_scripted_supervisor(_both_ok)

        # 4. Combined request where Flight API fails -> reports flight failure + real hotel results
        def _flight_err(_ts):
            r = ask_supervisor(
                f"Plan a trip with flights and hotels from Cairo to London {dep} to {ret}.",
                thread_id="comb_f_err",
            )
            self.assertIn("HTTP 429", r)
            self.assertIn("Budget Stay London", r)

        self._run_with_scripted_supervisor(
            _flight_err,
            flight_reply="Flight search rate limit (HTTP 429) reached; no flights available.",
            hotel_reply="Budget Stay London USD 210",
        )

        # 5. Combined request where Hotel API fails -> reports hotel failure + real flight results
        def _hotel_err(_ts):
            r = ask_supervisor(
                f"Plan a trip with flights and hotels from Cairo to London {dep} to {ret}.",
                thread_id="comb_h_err",
            )
            self.assertIn("EgyptAir", r)
            self.assertIn("HTTP 503", r)

        self._run_with_scripted_supervisor(
            _hotel_err,
            flight_reply="EgyptAir one-way CAI->LHR USD 320",
            hotel_reply="Hotel search unavailable (HTTP 503 upstream outage).",
        )

        # 6. Combined request where BOTH APIs fail -> reports both errors with zero invented options
        def _both_err(_ts):
            r = ask_supervisor(
                f"Plan a trip with flights and hotels from Cairo to London {dep} to {ret}.",
                thread_id="comb_both_err",
            )
            self.assertIn("HTTP 429", r)
            self.assertIn("HTTP 503", r)
            self.assertNotIn("EgyptAir", r)
            self.assertNotIn("Budget Stay London", r)

        self._run_with_scripted_supervisor(
            _both_err,
            flight_reply="Flight search rate limit (HTTP 429) reached; no flights available.",
            hotel_reply="Hotel search unavailable (HTTP 503 upstream outage).",
        )


class TestFrontendPromptAndInteractions(unittest.TestCase):
    """Test prompt generation, editing, Send to Chat, and Search Now via AppTest."""

    def test_generate_travel_prompt_dynamic(self) -> None:
        import app as voyage_app

        dep, ret = _future_date(20), _future_date(25)
        f_prompt = voyage_app.generate_travel_prompt(
            True,
            False,
            flight_inputs={
                "trip_type": "Round-trip",
                "from_airport": "CAI",
                "to_airport": "LHR",
                "departure_date": dep,
                "return_date": ret,
                "adults": 2,
                "travel_class": "Economy",
                "currency": "USD",
            },
        )
        self.assertIn("Cairo (CAI)", f_prompt)
        self.assertIn("London (LHR)", f_prompt)
        self.assertIn("2 adult(s)", f_prompt)
        self.assertIn("Economy", f_prompt)

        h_prompt = voyage_app.generate_travel_prompt(
            False,
            True,
            hotel_inputs={
                "city_name": "London",
                "checkin": dep,
                "checkout": ret,
                "adults": 2,
                "children_ages": [7],
                "rooms": 1,
                "currency": "USD",
                "guest_nationality": "US",
            },
        )
        self.assertIn("hotels in London", h_prompt)
        self.assertIn("children ages: 7", h_prompt)

        both_prompt = voyage_app.generate_travel_prompt(
            True,
            True,
            flight_inputs={"trip_type": "One-way", "from_airport": "CAI", "to_airport": "LHR", "departure_date": dep, "adults": 1, "travel_class": "Economy", "currency": "USD"},
            hotel_inputs={"city_name": "London", "checkin": dep, "checkout": ret, "adults": 2, "rooms": 1, "currency": "USD", "guest_nationality": "US"},
        )
        self.assertIn("Also find hotels in London", both_prompt)
        self.assertEqual(voyage_app.generate_travel_prompt(False, False), "")

    def test_ui_agent_toggles_and_unified_chat_prompt(self) -> None:
        dep, ret = _future_date(30), _future_date(33)
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)

        # 1. Default state: Flight selected only -> Flight fields shown, Hotel fields hidden
        self.assertTrue(at.session_state["select_flight_agent"])
        self.assertFalse(at.session_state["select_hotel_agent"])
        self.assertEqual(len(at.text_area), 1)  # Single unified chat input (no separate prompt box)
        self.assertTrue(any(sb.key == "flight_origin" for sb in at.selectbox))
        self.assertFalse(any(sb.key == "hotel_destination" for sb in at.selectbox))
        self.assertIn("Cairo (CAI)", at.text_area(key="chat_input_text").value)

        # 2. Both agents selected -> both Flight and Hotel fields shown & prompt updates inside chat input
        at.button(key="toggle_hotel_agent").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["select_flight_agent"])
        self.assertTrue(at.session_state["select_hotel_agent"])
        self.assertTrue(any(sb.key == "flight_origin" for sb in at.selectbox))
        self.assertTrue(any(sb.key == "hotel_destination" for sb in at.selectbox))
        self.assertIn("Also find hotels in", at.text_area(key="chat_input_text").value)

        # 3. Manual edit inside unified chat input is preserved when toggling an agent, and Sync restores it
        custom_msg = f"Plan a trip from Cairo to London from {dep} to {ret} for 2 adults."
        at.text_area(key="chat_input_text").set_value(custom_msg).run()
        at.button(key="toggle_flight_agent").click().run()  # Switch to Hotel-only
        self.assertFalse(at.session_state["select_flight_agent"])
        self.assertTrue(at.session_state["select_hotel_agent"])
        self.assertFalse(any(sb.key == "flight_origin" for sb in at.selectbox))
        self.assertTrue(any(sb.key == "hotel_destination" for sb in at.selectbox))
        self.assertEqual(at.text_area(key="chat_input_text").value, custom_msg)
        self.assertTrue(any(b.key == "btn_sync_prompt" for b in at.button))

        at.button(key="btn_sync_prompt").click().run()
        self.assertIn("Find hotels in", at.text_area(key="chat_input_text").value)

        # 4. Neither selected -> clear info prompt and disabled Search Now button
        at.button(key="toggle_hotel_agent").click().run()
        self.assertFalse(at.session_state["select_flight_agent"])
        self.assertFalse(at.session_state["select_hotel_agent"])
        self.assertTrue(any("Select **Flight Agent**" in i.value for i in at.info))
        self.assertTrue(at.button(key="btn_search_now").disabled)
        self.assertEqual(at.text_area(key="chat_input_text").value, "")

        # 5. Send edited prompt and normal follow-up via the single Travel Supervisor chat input
        # Re-open AppTest under patched ask_supervisor so AppTest binds the mock instead of live Ollama
        with patch(
            "supervisor.travel_supervisor.ask_supervisor",
            side_effect=[
                "Combined: EgyptAir USD 320 and Budget Stay London USD 210.",
                "Cheaper option: Budget Stay London USD 210.",
            ],
        ) as mock_ask:
            at_chat = AppTest.from_file(APP_PATH, default_timeout=15).run()
            initial_tid = at_chat.session_state["chat_thread_id"]
            at_chat.text_area(key="chat_input_text").set_value(custom_msg).run()
            at_chat.button(key="btn_send_chat").click().run()
            self.assertFalse(at_chat.exception)
            self.assertEqual(mock_ask.call_count, 1)
            self.assertEqual(mock_ask.call_args.kwargs["thread_id"], initial_tid)
            self.assertGreaterEqual(len(at_chat.chat_message), 2)
            self.assertEqual(at_chat.text_area(key="chat_input_text").value, "")

            # Normal follow-up in the same chat conversation reuses thread_id
            at_chat.text_area(key="chat_input_text").set_value("Make it cheaper").run()
            at_chat.button(key="btn_send_chat").click().run()
            self.assertFalse(at_chat.exception)
            self.assertEqual(mock_ask.call_count, 2)
            self.assertEqual(mock_ask.call_args.kwargs["thread_id"], initial_tid)
            self.assertGreaterEqual(len(at_chat.chat_message), 4)

            # New conversation resets messages and rotates thread_id
            at_chat.button(key="btn_new_chat").click().run()
            self.assertEqual(len(at_chat.chat_message), 0)
            self.assertNotEqual(at_chat.session_state["chat_thread_id"], initial_tid)

    def test_ui_search_now_routing_all_modes(self) -> None:
        # Flight only -> FlightAgent.search directly
        at_flight = AppTest.from_file(APP_PATH, default_timeout=15).run()
        with patch("agents.flight_agent.FlightAgent.search", return_value={"success": True, "data": {}, "raw": _sample_flight_response(), "summary": "Flight summary", "error": None, "tool_called": "search_oneway_flights", "tool_args": {}}) as mock_flight_direct:
            at_flight.button(key="btn_search_now").click().run()
            self.assertFalse(at_flight.exception)
            self.assertEqual(mock_flight_direct.call_count, 1)

        # Hotel only -> HotelAgent.search directly
        at_hotel = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at_hotel.button(key="toggle_hotel_agent").click().run()
        at_hotel.button(key="toggle_flight_agent").click().run()
        with patch("agents.hotel_agent.HotelAgent.search", return_value={"success": True, "data": parse_hotel_rates_response(_sample_nuitee_response()), "summary": "Hotels found", "error": None, "tool_called": "search_hotel_rates", "tool_args": {}}) as mock_hotel_direct:
            at_hotel.button(key="btn_search_now").click().run()
            self.assertFalse(at_hotel.exception)
            self.assertEqual(mock_hotel_direct.call_count, 1)
            rendered = "\n".join(m.value for m in at_hotel.markdown)
            self.assertIn("Grand London Hotel", rendered)

        # Both selected -> TravelSupervisor.coordinate_search coordinates FlightAgent + HotelAgent
        at_both = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at_both.button(key="toggle_hotel_agent").click().run()
        with patch("agents.flight_agent.FlightAgent.search", return_value={"success": True, "data": {}, "raw": _sample_flight_response(), "summary": "Flight summary", "error": None, "tool_called": "search_oneway_flights", "tool_args": {}}) as mock_fs, \
             patch("agents.hotel_agent.HotelAgent.search", return_value={"success": True, "data": parse_hotel_rates_response(_sample_nuitee_response()), "summary": "Hotels found", "error": None, "tool_called": "search_hotel_rates", "tool_args": {}}) as mock_hs:
            at_both.button(key="btn_search_now").click().run()
            self.assertFalse(at_both.exception)
            self.assertEqual(mock_fs.call_count, 1)
            self.assertEqual(mock_hs.call_count, 1)


if __name__ == "__main__":
    unittest.main()
