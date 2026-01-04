"""Base Agent - Interface and common helpers for all agents."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from core.types import (
    LLMMessage,
    LLMResponse,
    Ticket,
    TicketMetrics,
    TicketResult,
)

if TYPE_CHECKING:
    from core.tool_runtime import ToolRuntime
    from llm.client import LLMClient


class Agent(ABC):
    """
    Abstract base class for all ATP agents.

    Agents read a ticket, perform work (possibly using tools and LLM),
    and return a structured result.
    """

    name: str = "base"
    description: str = "Base agent"
    tags: list[str] = []

    def __init__(self, llm: "LLMClient"):
        self.llm = llm
        self._current_metrics = TicketMetrics()

    def reset_metrics(self) -> None:
        """Reset metrics for a new ticket execution."""
        self._current_metrics = TicketMetrics()

    def get_metrics(self) -> TicketMetrics:
        """Get the current accumulated metrics."""
        return self._current_metrics

    async def call_llm(
        self,
        messages: list[LLMMessage],
        **kwargs,
    ) -> LLMResponse:
        """Make an LLM call and track metrics."""
        response = await self.llm.complete(messages, **kwargs)
        self._current_metrics.llm_calls += 1
        self._current_metrics.tokens_in += response.tokens_in
        self._current_metrics.tokens_out += response.tokens_out
        return response

    async def call_llm_structured(
        self,
        messages: list[LLMMessage],
        schema,
        **kwargs,
    ):
        """Make a structured LLM call and track metrics."""
        # The structured call internally calls complete, which we track
        result = await self.llm.structured(messages, schema, **kwargs)
        self._current_metrics.llm_calls += 1
        # Note: tokens are tracked in the underlying complete call
        return result

    def record_tool_call(self) -> None:
        """Record that a tool call was made."""
        self._current_metrics.tool_calls += 1

    @abstractmethod
    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """
        Execute the ticket and return a result.

        Args:
            ticket: The ticket to execute
            tool_runtime: Runtime for tool calls (file I/O, shell, etc.)

        Returns:
            TicketResult with artifacts, confidence, and any errors
        """
        pass

    def build_system_prompt(self, ticket: Ticket) -> str:
        """Build a system prompt for the agent based on the ticket."""
        return f"""You are an AI agent working on a specific task.

Your objective: {ticket.objective}

Available inputs: {', '.join(ticket.inputs) if ticket.inputs else 'None'}
Expected outputs: {', '.join(ticket.outputs) if ticket.outputs else 'Not specified'}

Additional context: {ticket.context if ticket.context else 'None'}

Complete the objective thoroughly and accurately. Be specific and actionable."""

    def build_task_prompt(self, ticket: Ticket) -> str:
        """Build the main task prompt for the agent."""
        return f"""Please complete the following task:

**Objective:** {ticket.objective}

**Tags:** {', '.join(ticket.tags) if ticket.tags else 'None'}

Think through the problem step by step and provide a complete solution."""


class AgentRegistry:
    """Registry for agent types."""

    def __init__(self):
        self._agents: dict[str, Agent] = {}
        self._agent_factories: dict[str, type[Agent]] = {}

    def register(self, agent_class: type[Agent]) -> None:
        """Register an agent class."""
        self._agent_factories[agent_class.name] = agent_class

    def register_instance(self, agent: Agent) -> None:
        """Register an instantiated agent."""
        self._agents[agent.name] = agent

    def get(self, name: str) -> Agent | None:
        """Get an agent by name."""
        return self._agents.get(name)

    def get_or_create(self, name: str, llm: "LLMClient") -> Agent | None:
        """Get an existing agent or create from factory."""
        if name in self._agents:
            return self._agents[name]
        if name in self._agent_factories:
            agent = self._agent_factories[name](llm)
            self._agents[name] = agent
            return agent
        return None

    def list_agents(self) -> list[str]:
        """List all registered agent names."""
        return list(set(self._agents.keys()) | set(self._agent_factories.keys()))

    def get_agent_for_tags(self, tags: list[str]) -> str | None:
        """Find an agent that matches the given tags."""
        for name, agent in self._agents.items():
            if any(tag in agent.tags for tag in tags):
                return name
        return None


# Global registry
registry = AgentRegistry()

