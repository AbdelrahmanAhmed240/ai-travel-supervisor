from datetime import date, timedelta
from typing import Any
from unittest.mock import Mock, patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from agents import flight_agent as fa
from agents import hotel_agent as ha
from supervisor import travel_supervisor as ts


def _future_date(days=14):
    return (date.today() + timedelta(days=days)).isoformat()


class ScriptedTravelModel(BaseChatModel):
    """Minimal deterministic chat model for offline supervisor graph tests."""

    tool_calls_log: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-travel-model"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system_text = messages[0].content if isinstance(messages[0], SystemMessage) else ""
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        human_text = last_human.content if last_human else ""
        last_human_idx = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1,
        )
        turn_messages = messages[last_human_idx + 1 :]

        if "Flight Search Specialist" in system_text:
            flight_tool_msgs = [
                m for m in turn_messages if isinstance(m, ToolMessage) and m.name == "one_way_flight_search"
            ]
            if not flight_tool_msgs:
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
                        "id": "call_flight_1",
                        "type": "tool_call",
                    }],
                )
            else:
                reply = AIMessage(content=f"Flight specialist found: {flight_tool_msgs[-1].content}")
            return ChatResult(generations=[ChatGeneration(message=reply)])

        if "Hotel Search Specialist" in system_text:
            hotel_tool_msgs = [
                m for m in turn_messages if isinstance(m, ToolMessage) and m.name == "hotel_rates_search"
            ]
            if not hotel_tool_msgs:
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
                        "id": "call_hotel_1",
                        "type": "tool_call",
                    }],
                )
            else:
                reply = AIMessage(content=f"Hotel specialist found: {hotel_tool_msgs[-1].content}")
            return ChatResult(generations=[ChatGeneration(message=reply)])

        lower = human_text.lower()
        agent_replies = [
            m.content
            for m in turn_messages
            if isinstance(m, AIMessage) and not m.tool_calls and m.content
        ]

        if "flight" in lower and "hotel" in lower:
            self.tool_calls_log.append("transfer_to_flight_and_hotel_agents")
            reply = AIMessage(
                content="",
                tool_calls=[{
                    "name": "transfer_to_flight_and_hotel_agents",
                    "args": {"flight_task": human_text, "hotel_task": human_text},
                    "id": "call_sup_both",
                    "type": "tool_call",
                }],
            )
        elif "flight" in lower:
            if not agent_replies:
                self.tool_calls_log.append("transfer_to_flight_agent")
                reply = AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "transfer_to_flight_agent",
                        "args": {},
                        "id": "call_sup_flight",
                        "type": "tool_call",
                    }],
                )
            else:
                reply = AIMessage(content=f"Supervisor flight summary: {agent_replies[-1]}")
        elif "hotel" in lower:
            if not agent_replies:
                self.tool_calls_log.append("transfer_to_hotel_agent")
                reply = AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "transfer_to_hotel_agent",
                        "args": {},
                        "id": "call_sup_hotel",
                        "type": "tool_call",
                    }],
                )
            else:
                reply = AIMessage(content=f"Supervisor hotel summary: {agent_replies[-1]}")
        elif "my name" in lower:
            prior_humans = [m.content for m in messages if isinstance(m, HumanMessage)]
            remembered = next((t for t in prior_humans[:-1] if "i am " in t.lower()), None)
            if remembered:
                name = remembered.split()[-1].rstrip(".")
                reply = AIMessage(content=f"Your name is {name}.")
            else:
                reply = AIMessage(content="I do not know your name yet.")
        else:
            reply = AIMessage(content="Hello! Tell me where you want to fly or stay.")

        return ChatResult(generations=[ChatGeneration(message=reply)])


def _setup_supervisor(monkeypatch):
    model = ScriptedTravelModel(tool_calls_log=[])
    fake_flight_agent = fa.get_flight_agent(model=model)
    fake_hotel_agent = ha.get_hotel_agent(model=model)
    monkeypatch.setattr(ts, "_supervisor_app", None)
    monkeypatch.setattr(ts, "get_model", lambda: model)
    monkeypatch.setattr(ts, "flight_agent", fake_flight_agent)
    monkeypatch.setattr(ts, "hotel_agent", fake_hotel_agent)
    return model


def test_get_travel_supervisor_caches_singleton(monkeypatch):
    _setup_supervisor(monkeypatch)

    first = ts.get_travel_supervisor()
    second = ts.get_travel_supervisor()

    assert first is second


def test_supervisor_routes_flight_only_to_flight_agent(monkeypatch):
    model = _setup_supervisor(monkeypatch)

    with patch.object(
        fa,
        "search_oneway_flights",
        return_value=[{"airline": "EgyptAir", "price_as_number": 320, "currency": "USD", "stops": 0}],
    ) as mock_flights, patch.object(ha, "search_hotel_rates") as mock_hotels:
        reply = ts.ask_supervisor("Find a flight from CAI to LHR", thread_id="t-flight")

    assert model.tool_calls_log == ["transfer_to_flight_agent"]
    assert "EgyptAir" in reply
    mock_flights.assert_called_once()
    mock_hotels.assert_not_called()


def test_supervisor_routes_hotel_only_to_hotel_agent(monkeypatch):
    model = _setup_supervisor(monkeypatch)
    fake_raw_hotels = {
        "provider": "nuitee",
        "hotels": [{"id": "h1", "name": "Thames View Hotel", "rating": 8.9}],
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

    with patch.object(ha, "search_hotel_rates", return_value=fake_raw_hotels) as mock_hotels, patch.object(
        fa, "search_oneway_flights"
    ) as mock_flights:
        reply = ts.ask_supervisor("Find a hotel in London", thread_id="t-hotel")

    assert model.tool_calls_log == ["transfer_to_hotel_agent"]
    assert "Thames View Hotel" in reply
    mock_hotels.assert_called_once()
    mock_flights.assert_not_called()


def test_supervisor_combined_request_calls_both_agents(monkeypatch):
    model = _setup_supervisor(monkeypatch)
    fake_raw_hotels = {
        "provider": "nuitee",
        "hotels": [{"id": "h1", "name": "London Palace", "rating": 9.1}],
        "data": [{
            "hotelId": "h1",
            "roomTypes": [{
                "offerId": "o1",
                "rates": [{
                    "rateId": "r1",
                    "name": "Deluxe",
                    "retailRate": {"total": [{"amount": 250, "currency": "USD"}]},
                    "cancellationPolicies": {"refundableTag": "RFN"},
                }],
            }],
        }],
    }

    with patch.object(
        fa,
        "search_oneway_flights",
        return_value=[{"airline": "British Airways", "price_as_number": 410, "currency": "USD", "stops": 0}],
    ) as mock_flights, patch.object(ha, "search_hotel_rates", return_value=fake_raw_hotels) as mock_hotels:
        reply = ts.ask_supervisor("I need a flight and a hotel in London", thread_id="t-both")

    assert model.tool_calls_log == ["transfer_to_flight_and_hotel_agents"]
    assert "FLIGHT RESULTS:" in reply and "British Airways" in reply
    assert "HOTEL RESULTS:" in reply and "London Palace" in reply
    mock_flights.assert_called_once()
    mock_hotels.assert_called_once()


def test_transfer_to_flight_and_hotel_agents_isolates_failure_and_accepts_dicts(monkeypatch):
    bad_flight_agent = Mock()
    bad_flight_agent.invoke.side_effect = RuntimeError("Flight upstream down")
    good_hotel_agent = Mock()
    good_hotel_agent.invoke.return_value = {"messages": [AIMessage(content="Hotel OK")]}

    monkeypatch.setattr(ts, "flight_agent", bad_flight_agent)
    monkeypatch.setattr(ts, "hotel_agent", good_hotel_agent)

    combined = ts.transfer_to_flight_and_hotel_agents.invoke({
        "flight_task": {"origin": "CAI", "destination": "LHR"},
        "hotel_task": {"city": "London", "country": "GB"},
    })

    assert "Flight search failed (RuntimeError: Flight upstream down)" in combined
    assert "Hotel OK" in combined


def test_supervisor_followup_memory_and_thread_isolation(monkeypatch):
    model = _setup_supervisor(monkeypatch)

    greeting = ts.ask_supervisor("Hello!", thread_id="thread-a")
    assert "Hello!" in greeting
    assert model.tool_calls_log == []

    ts.ask_supervisor("I am Nadia", thread_id="thread-a")
    remembered = ts.ask_supervisor("What is my name?", thread_id="thread-a")
    isolated = ts.ask_supervisor("What is my name?", thread_id="thread-b")

    assert "Nadia" in remembered
    assert "Nadia" not in isolated


def test_importing_supervisor_does_not_initialize_llm():
    import importlib
    import config

    with patch.object(config, "get_llm", side_effect=AssertionError("LLM initialized at import time")):
        importlib.reload(ts)
