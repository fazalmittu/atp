"""Router - Assigns tickets to appropriate agents."""

import re
from typing import Optional

from core.types import Ticket


class Router:
    """
    Routes tickets to appropriate agents based on tags and objective keywords.

    V1: Rule-based routing using keyword matching.
    V2 (later): Adaptive routing based on success rates and agent capabilities.
    """

    # Keyword patterns for each agent type
    ROUTING_RULES = {
        "code": [
            r"\bimplement\b",
            r"\bcode\b",
            r"\bfunction\b",
            r"\bclass\b",
            r"\bapi\b",
            r"\btest\b",
            r"\bunit test\b",
            r"\bbug\b",
            r"\bfix\b",
            r"\brefactor\b",
            r"\bpython\b",
            r"\bjavascript\b",
            r"\btypescript\b",
            r"\bmodule\b",
            r"\bscript\b",
        ],
        "data": [
            r"\bcsv\b",
            r"\bdataframe\b",
            r"\bpandas\b",
            r"\banalyze\b",
            r"\banalysis\b",
            r"\bclean\b",
            r"\bcleaning\b",
            r"\baggregate\b",
            r"\bstatistics\b",
            r"\bdataset\b",
            r"\bdata\b",
            r"\btransform\b",
            r"\banomaly\b",
            r"\bmetrics\b",
        ],
        "plan": [
            r"\bplan\b",
            r"\bschedule\b",
            r"\bbudget\b",
            r"\bagenda\b",
            r"\bvenue\b",
            r"\blogistics\b",
            r"\btrip\b",
            r"\bevent\b",
            r"\btimeline\b",
            r"\bchecklist\b",
            r"\bresearch\b",
            r"\bdocument\b",
            r"\breview\b",
            r"\bdesign\b",
            r"\bapproach\b",
        ],
    }

    def __init__(self, default_agent: str = "generalist"):
        self.default_agent = default_agent
        self._compiled_rules: dict[str, list[re.Pattern]] = {}
        self._compile_rules()

    def _compile_rules(self) -> None:
        """Compile regex patterns for efficiency."""
        for agent, patterns in self.ROUTING_RULES.items():
            self._compiled_rules[agent] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def assign(self, ticket: Ticket) -> str:
        """
        Assign an agent to a ticket.

        Args:
            ticket: The ticket to route

        Returns:
            Name of the agent to assign
        """
        # First, check tags for explicit routing
        agent = self._match_by_tags(ticket.tags)
        if agent:
            return agent

        # Then, check objective keywords
        agent = self._match_by_objective(ticket.objective)
        if agent:
            return agent

        # Fall back to default
        return self.default_agent

    def _match_by_tags(self, tags: list[str]) -> Optional[str]:
        """Match agent by ticket tags."""
        tags_lower = [t.lower() for t in tags]

        # Direct tag matches
        if any(t in ["code", "python", "javascript", "implementation", "testing"] for t in tags_lower):
            return "code"
        if any(t in ["data", "csv", "analysis", "pandas", "cleaning"] for t in tags_lower):
            return "data"
        if any(t in ["planning", "schedule", "budget", "research", "documentation"] for t in tags_lower):
            return "plan"

        return None

    def _match_by_objective(self, objective: str) -> Optional[str]:
        """Match agent by objective keywords."""
        scores: dict[str, int] = {}

        for agent, patterns in self._compiled_rules.items():
            score = sum(1 for p in patterns if p.search(objective))
            if score > 0:
                scores[agent] = score

        if scores:
            # Return agent with highest score
            return max(scores.items(), key=lambda x: x[1])[0]

        return None

    def suggest_agents(self, ticket: Ticket, count: int = 3) -> list[str]:
        """
        Suggest multiple agents that could handle a ticket.

        Args:
            ticket: The ticket to analyze
            count: Number of suggestions to return

        Returns:
            List of agent names, ordered by relevance
        """
        suggestions = []

        # Score all agents
        scores: dict[str, float] = {}

        for agent, patterns in self._compiled_rules.items():
            # Objective match score
            obj_score = sum(1 for p in patterns if p.search(ticket.objective))

            # Tag match score
            tag_score = sum(
                1 for tag in ticket.tags
                if any(p.search(tag) for p in patterns)
            )

            total = obj_score * 2 + tag_score  # Weight objective higher
            if total > 0:
                scores[agent] = total

        # Sort by score descending
        sorted_agents = sorted(scores.items(), key=lambda x: -x[1])
        suggestions = [a for a, _ in sorted_agents[:count]]

        # Always include generalist as fallback
        if len(suggestions) < count and self.default_agent not in suggestions:
            suggestions.append(self.default_agent)

        return suggestions[:count]


# Singleton instance
router = Router()

