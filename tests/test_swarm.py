import importlib
from datetime import date, timedelta
from typing import Any
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

import config
from agents import flight_agent as fa
from agents import hotel_agent as ha
from swarm import travel_swarm as ts


def _future_date(days=14):
    return (date.today() + timedelta(days=days)).isoformat()


class ScriptedSwarmModel(BaseChatModel):
    """Deterministic chat model for offline two-agent LangGraph Swarm tests."""

    handoffs_log: list[str] = []
    agents_invoked: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-swarm-model"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system_text = messages[0].content if isinstance(messages[0], SystemMessage) else ""
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        human_text = last_human.content if last_human else ""
        lower = human_text.lower()
        last_human_idx = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1,
        )
        turn_messages = messages[last_human_idx + 1 :]
        flight_tool_msgs = [
            m for m in turn_messages if isinstance(m, ToolMessage) and m.name == "one_way_flight_search"
        ]
        hotel_tool_msgs = [
            m for m in turn_messages if isinstance(m, ToolMessage) and m.name == "hotel_rates_search"
        ]

        if "Flight Search Specialist" in system_text:
            self.agents_invoked.append("flight_agent")
            if "flight" in lower and not flight_tool_msgs:
                reply = AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "one_way_flight_search",
                        "args": {
                            "departure_date": _future_date(10),
                            "from_airport": "CAI",
                            "to_airport": "LHR",
                            "currency": "USD",
                        },
                        "id": "call_f1",
                        "type": "tool_call",
                    }],
                )
            elif "hotel" in lower and not hotel_tool_msgs:
                self.handoffs_log.append("transfer_to_hotel_agent")
                reply = AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "transfer_to_hotel_agent",
                        "args": {},
                        "id": "call_to_hotel",
                        "type": "tool_call",
                    }],
                )
            elif flight_tool_msgs:
                reply = AIMessage(content=f"Flight result: {flight_tool_msgs[-1].content}")
            elif "my name" in lower:
                prior_humans = [m.content for m in messages if isinstance(m, HumanMessage)]
                remembered = next((t for t in prior_humans[:-1] if "i am " in t.lower()), None)
                name = remembered.split()[-1].rstrip(".") if remembered else ""
                reply = AIMessage(content=f"Your name is {name}." if name else "I do not know your name yet.")
            else:
                reply = AIMessage(content="Hello! Tell me about flights or hotels.")
            return ChatResult(generations=[ChatGeneration(message=reply)])

        self.agents_invoked.append("hotel_agent")
        if "hotel" in lower and not hotel_tool_msgs:
            reply = AIMessage(
                content="",
                tool_calls=[{
                    "name": "hotel_rates_search",
                    "args": {
                        "checkin": _future_date(10),
                        "checkout": _future_date(13),
                        "city_name": "London",
                        "country_code": "GB",
                        "currency": "USD",
                    },
                    "id": "call_h1",
                    "type": "tool_call",
                }],
            )
        elif "flight" in lower and not flight_tool_msgs:
            self.handoffs_log.append("transfer_to_flight_agent")
            reply = AIMessage(
                content="",
                tool_calls=[{
                    "name": "transfer_to_flight_agent",
                    "args": {},
                    "id": "call_to_flight",
                    "type": "tool_call",
                }],
            )
        elif hotel_tool_msgs and flight_tool_msgs:
            reply = AIMessage(
                content=(
                    f"Flight result: {flight_tool_msgs[-1].content}\n"
                    f"Hotel result: {hotel_tool_msgs[-1].content}"
                )
            )
        else:
            reply = AIMessage(content=f"Hotel result: {hotel_tool_msgs[-1].content}")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _setup_swarm(monkeypatch):
    model = ScriptedSwarmModel(handoffs_log=[], agents_invoked=[])
    monkeypatch.setattr(ts, "_swarm_app", None)
    monkeypatch.setattr(ts, "get_model", lambda: model)
    return model


def _sample_raw_hotels(name="Thames View Hotel"):
    return {
        "provider": "nuitee",
        "hotels": [{"id": "h1", "name": name, "rating": 8.9}],
        "data": [{
            "hotelId": "h1",
            "roomTypes": [{
                "offerId": "o1",
                "rates": [{
                    "rateId": "r1",
                    "name": "Standard",
                    "retailRate": {"total": [{"amount": 180, "currency": "USD"}]},
                    "cancellationPolicies": {"refundableTag": "RFN"},
                }],
            }],
        }],
    }


def test_get_travel_swarm_caches_singleton(monkeypatch):
    _setup_swarm(monkeypatch)

    first = ts.get_travel_swarm()
    second = ts.get_travel_swarm()

    assert first is second


def test_swarm_flight_only_starts_at_flight_agent(monkeypatch):
    model = _setup_swarm(monkeypatch)

    with patch.object(
        fa,
        "search_oneway_flights",
        return_value=[{"airline": "EgyptAir", "price_as_number": 320, "currency": "USD", "stops": 0}],
    ) as mock_flights, patch.object(ha, "search_hotel_rates") as mock_hotels:
        reply = ts.ask_swarm("Find a flight from CAI to LHR", thread_id="swarm-flight")

    assert model.handoffs_log == []
    assert model.agents_invoked[0] == "flight_agent"
    assert "EgyptAir" in reply
    mock_flights.assert_called_once()
    mock_hotels.assert_not_called()


def test_swarm_hotel_request_hands_off_and_back_on_followup(monkeypatch):
    model = _setup_swarm(monkeypatch)

    with patch.object(ha, "search_hotel_rates", return_value=_sample_raw_hotels()) as mock_hotels, patch.object(
        fa,
        "search_oneway_flights",
        return_value=[{"airline": "EgyptAir", "price_as_number": 310, "currency": "USD", "stops": 0}],
    ) as mock_flights:
        hotel_reply = ts.ask_swarm("Find a hotel in London", thread_id="swarm-handoff")
        assert model.handoffs_log == ["transfer_to_hotel_agent"]
        assert "Thames View Hotel" in hotel_reply
        mock_hotels.assert_called_once()
        mock_flights.assert_not_called()

        # Since hotel_agent remained active in this thread, a flight follow-up hands off back to flight_agent.
        flight_reply = ts.ask_swarm("Now find a flight from CAI to LHR", thread_id="swarm-handoff")
        assert model.handoffs_log == ["transfer_to_hotel_agent", "transfer_to_flight_agent"]
        assert "EgyptAir" in flight_reply
        mock_flights.assert_called_once()


def test_swarm_combined_request_runs_both_agents(monkeypatch):
    model = _setup_swarm(monkeypatch)

    with patch.object(
        fa,
        "search_oneway_flights",
        return_value=[{"airline": "British Airways", "price_as_number": 410, "currency": "USD", "stops": 0}],
    ) as mock_flights, patch.object(
        ha, "search_hotel_rates", return_value=_sample_raw_hotels("London Palace")
    ) as mock_hotels:
        reply = ts.ask_swarm("I need a flight and hotel in London", thread_id="swarm-both")

    assert model.handoffs_log == ["transfer_to_hotel_agent"]
    assert "British Airways" in reply
    assert "London Palace" in reply
    mock_flights.assert_called_once()
    mock_hotels.assert_called_once()


def test_swarm_memory_and_thread_isolation(monkeypatch):
    _setup_swarm(monkeypatch)

    greeting = ts.ask_swarm("Hello!", thread_id="swarm-a")
    assert "Hello!" in greeting

    ts.ask_swarm("I am Nadia", thread_id="swarm-a")
    remembered = ts.ask_swarm("What is my name?", thread_id="swarm-a")
    isolated = ts.ask_swarm("What is my name?", thread_id="swarm-b")

    assert "Nadia" in remembered
    assert "Nadia" not in isolated


def test_importing_swarm_does_not_initialize_llm():
    with patch.object(config, "get_llm", side_effect=AssertionError("LLM initialized at import time")):
        importlib.reload(ts)
