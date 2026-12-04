"""Shared multi-agent communication contracts and agent registry.

Provides lightweight, framework-agnostic interfaces so future specialized agents
(Hotel, Budget, Activity, Itinerary) and a future Travel Supervisor can integrate
without modifying existing agents or tightly coupling imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class AgentCapability:
    """Metadata describing a specialized agent's domain and supported actions."""

    name: str
    domain: str
    description: str
    supported_actions: tuple[str, ...] = ()
    active: bool = True


@dataclass
class AgentRequest:
    """Standardized input payload passed from a Supervisor or caller to an agent."""

    action: str
    parameters: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    correlation_id: str | None = None


@dataclass
class AgentResponse:
    """Standardized output payload returned by any specialized travel agent."""

    agent_name: str
    success: bool
    data: Any = None
    summary: str = ""
    error: str | None = None
    error_code: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TravelAgent(Protocol):
    """Protocol implemented by all specialized Voyage AI travel agents."""

    @property
    def capability(self) -> AgentCapability:
        """Return immutable metadata describing this agent."""
        ...

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute a structured request within this agent's domain."""
        ...


class AgentRegistry:
    """In-memory registry for discovering and routing to independent agents.

    A future Travel Supervisor can query registered capabilities by name or
    domain without hardcoding agent implementations.
    """

    def __init__(self) -> None:
        self._agents: dict[str, TravelAgent] = {}

    def register(self, agent: TravelAgent) -> None:
        """Register an agent instance by its unique capability name."""
        name = agent.capability.name
        if not name or not name.strip():
            raise ValueError("Agent capability name cannot be empty.")
        self._agents[name] = agent

    def unregister(self, name: str) -> None:
        """Remove an agent from the registry if present."""
        self._agents.pop(name, None)

    def get(self, name: str) -> TravelAgent | None:
        """Look up a registered agent by its name."""
        return self._agents.get(name)

    def get_by_domain(self, domain: str) -> list[TravelAgent]:
        """Return all registered agents serving a given domain (e.g. 'flight')."""
        target = domain.strip().lower()
        return [
            agent
            for agent in self._agents.values()
            if agent.capability.domain.strip().lower() == target
        ]

    def list_capabilities(self) -> list[AgentCapability]:
        """Return capability descriptors for all registered agents."""
        return [agent.capability for agent in self._agents.values()]
