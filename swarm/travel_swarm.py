"""Two-agent Travel Swarm built with LangGraph `create_swarm()`."""
from __future__ import annotations
from agents.flight_agent import FLIGHT_AGENT_PROMPT, _get_flight_tools
from agents.hotel_agent import HOTEL_AGENT_PROMPT, _get_hotel_tools
from config import get_model

FLIGHT_SWARM_PROMPT = (
    f"{FLIGHT_AGENT_PROMPT.strip()}\n"
    "9. If the user asks about hotels, stays, or accommodations "
    "(including after you answer flight options), call `transfer_to_hotel_agent`."
)

HOTEL_SWARM_PROMPT = (
    f"{HOTEL_AGENT_PROMPT.strip()}\n"
    "9. If the user asks about flights, airfare, or airlines "
    "(including after you answer hotel options), call `transfer_to_flight_agent`."
)

_swarm_app = None

def get_travel_swarm(model=None):
    """Build and cache the two-agent LangGraph Swarm compiled with InMemorySaver."""
    global _swarm_app

    if model is None and _swarm_app is not None:
        return _swarm_app

    from langchain.agents import create_agent
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph_swarm import create_handoff_tool, create_swarm

    resolved_model = model or get_model()

    flight_agent = create_agent(
        resolved_model,
        tools=[
            *_get_flight_tools().values(),
            create_handoff_tool(
                agent_name="hotel_agent",
                description="Transfer to hotel_agent for hotel searches.",
            ),
        ],
        name="flight_agent",
        system_prompt=FLIGHT_SWARM_PROMPT,
    )

    hotel_agent = create_agent(
        resolved_model,
        tools=[
            *_get_hotel_tools().values(),
            create_handoff_tool(
                agent_name="flight_agent",
                description="Transfer to flight_agent for flight searches.",
            ),
        ],
        name="hotel_agent",
        system_prompt=HOTEL_SWARM_PROMPT,
    )

    swarm = create_swarm(
        [flight_agent, hotel_agent],
        default_active_agent="flight_agent",
    )

    compiled = swarm.compile(checkpointer=InMemorySaver())
    if model is None:
        _swarm_app = compiled
    return compiled

def ask_swarm(message: str, thread_id: str = "default") -> str:
    """Send a user message through the Travel Swarm and return its reply."""
    result = get_travel_swarm().invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return str(result["messages"][-1].content)