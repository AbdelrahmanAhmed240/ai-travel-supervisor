"""Travel Supervisor built on LangGraph `create_supervisor()`."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from langchain_core.tools import tool
from agents.flight_agent import get_flight_agent
from agents.hotel_agent import get_hotel_agent
from config import get_model

SUPERVISOR_PROMPT = """
You are a travel planning supervisor.

You manage two agents:
- flight_agent: handles flight searches.
- hotel_agent: handles hotel searches.

Rules:
1. Delegate flight requests to flight_agent.
2. Delegate hotel requests to hotel_agent.
3. For requests requiring both flights and hotels, use the combined handoff tool.
4. Combine the agents' actual results into one response. If one search succeeds and the other fails, return the successful results clearly alongside the failure.
5. Never invent prices, availability, flights, hotels, or booking links.
6. Report API errors honestly.
7. Answer follow-up questions using conversation history.
8. Ask for missing information when necessary.
""".strip()

def _normalize_task(task: str | dict[str, Any]) -> str:
    if isinstance(task, dict):
        return ", ".join(f"{k}: {v}" for k, v in task.items())
    return str(task).strip()

def _invoke_specialist(agent: Any, task: str, label: str) -> str:
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": task}]})
        return str(result["messages"][-1].content)
    except Exception as error:
        return f"{label} search failed ({type(error).__name__}: {error})"

flight_agent = None
hotel_agent = None
_supervisor_app = None

def _resolve_flight_agent():
    return flight_agent if flight_agent is not None else get_flight_agent()

def _resolve_hotel_agent():
    return hotel_agent if hotel_agent is not None else get_hotel_agent()

@tool(return_direct=True)
def transfer_to_flight_and_hotel_agents(
    flight_task: str | dict[str, Any],
    hotel_task: str | dict[str, Any],
) -> str:
    """Send flight and hotel tasks to their respective agents."""
    clean_flight_task = _normalize_task(flight_task)
    clean_hotel_task = _normalize_task(hotel_task)
    with ThreadPoolExecutor(max_workers=2) as executor:
        flight_future = executor.submit(_invoke_specialist, _resolve_flight_agent(), clean_flight_task, "Flight")
        hotel_future = executor.submit(_invoke_specialist, _resolve_hotel_agent(), clean_hotel_task, "Hotel")
        flight_text = flight_future.result()
        hotel_text = hotel_future.result()
    return f"FLIGHT RESULTS:\n{flight_text}\n\nHOTEL RESULTS:\n{hotel_text}"

def get_travel_supervisor():
    global _supervisor_app

    if _supervisor_app is None:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph_supervisor import create_supervisor

        workflow = create_supervisor(
            [_resolve_flight_agent(), _resolve_hotel_agent()],
            model=get_model(),
            tools=[transfer_to_flight_and_hotel_agents],
            prompt=SUPERVISOR_PROMPT,
            include_agent_name="inline",
        )

        _supervisor_app = workflow.compile(
            checkpointer=InMemorySaver()
        )

    return _supervisor_app

def ask_supervisor(message: str, thread_id: str = "default") -> str:
    result = get_travel_supervisor().invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )

    return str(result["messages"][-1].content)