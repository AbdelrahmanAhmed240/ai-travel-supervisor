from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph_supervisor import create_supervisor
from agents.flight_agent import flight_agent
from agents.hotel_agent import hotel_agent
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
4. Combine the agents' actual results into one response.
5. Never invent prices, availability, flights, hotels, or booking links.
6. Report API errors honestly.
7. Answer follow-up questions using conversation history.
8. Ask for missing information when necessary.
"""

@tool
def transfer_to_flight_and_hotel_agents(
    flight_task: str,
    hotel_task: str,
) -> str:
    """Send flight and hotel tasks to their respective agents."""
    flight_result = flight_agent.invoke({
        "messages": [{"role": "user", "content": flight_task}]
    })

    hotel_result = hotel_agent.invoke({
        "messages": [{"role": "user", "content": hotel_task}]
    })

    return (
        f"FLIGHT RESULTS:\n{flight_result['messages'][-1].content}\n\n"
        f"HOTEL RESULTS:\n{hotel_result['messages'][-1].content}"
    )

_supervisor_app = None

def get_travel_supervisor():
    global _supervisor_app

    if _supervisor_app is None:
        workflow = create_supervisor(
            [flight_agent, hotel_agent],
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

    return result["messages"][-1].content