"""Planner Agent - Decomposes root tasks into ticket DAGs."""

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from agents.base import Agent
from core.types import (
    DecompositionPlan,
    LLMMessage,
    Ticket,
    TicketPlan,
    TicketResult,
    TicketStatus,
)

if TYPE_CHECKING:
    from core.tool_runtime import ToolRuntime


class PlannerOutput(BaseModel):
    """Structured output from the planner."""

    reasoning: str = Field(..., description="Explanation of how the task was decomposed")
    tickets: list[TicketPlan] = Field(..., min_length=1, max_length=20)


class PlannerAgent(Agent):
    """
    Agent that decomposes a root task into a ticket DAG.

    Uses LLM to analyze the task and create appropriate subtasks,
    with fallback to rule-based decomposition if parsing fails.
    """

    name = "planner"
    description = "Decomposes tasks into structured ticket DAGs"
    tags = ["planning", "decomposition", "orchestration"]

    def __init__(self, llm, max_tickets: int = 20):
        super().__init__(llm)
        self.max_tickets = max_tickets

    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """
        Execute planning for a root task.

        The ticket's objective should be the root task description.
        Returns a result with the decomposition plan in the notes.
        """
        try:
            plan = await self.create_plan(ticket.objective, ticket.inputs, ticket.context)

            # Store plan as JSON in notes
            plan_json = plan.model_dump_json()

            return TicketResult(
                artifacts=[],
                confidence=0.9,
                notes=plan_json,
                metrics=self.get_metrics(),
            )
        except Exception as e:
            # Fallback to simple decomposition
            plan = self._fallback_decomposition(ticket.objective)
            return TicketResult(
                artifacts=[],
                confidence=0.6,
                notes=plan.model_dump_json(),
                errors=[f"Used fallback planning: {str(e)}"],
                metrics=self.get_metrics(),
            )

    async def create_plan(
        self,
        root_task: str,
        inputs: list[str] | None = None,
        context: dict | None = None,
    ) -> DecompositionPlan:
        """
        Create a decomposition plan for a root task.

        Args:
            root_task: The main task description
            inputs: Available input artifacts
            context: Additional context

        Returns:
            DecompositionPlan with tickets to create
        """
        system_prompt = """You are an expert task planner. Your job is to decompose complex tasks into smaller, actionable tickets that can be executed by specialized agents.

Guidelines:
1. Each ticket should have a clear, specific objective
2. Tickets should be as independent as possible
3. Use dependencies only when truly necessary
4. Include appropriate tags for routing (e.g., "code", "data", "planning")
5. Specify expected outputs for each ticket
6. Keep the total number of tickets reasonable (1-20)

Available agent types and their tags:
- Code Agent: ["code", "python", "javascript", "implementation", "testing"]
- Plan Agent: ["planning", "schedule", "budget", "logistics", "research"]
- Data Agent: ["data", "csv", "analysis", "cleaning", "aggregation"]
- Generalist Agent: handles anything else

When specifying dependencies, use the index of the ticket in your list (e.g., "0", "1", "2").
Dependencies refer to tickets that must complete before this one can start."""

        inputs_str = ", ".join(inputs) if inputs else "None"
        context_str = json.dumps(context) if context else "None"

        user_prompt = f"""Please decompose this task into tickets:

**Task:** {root_task}

**Available Inputs:** {inputs_str}

**Additional Context:** {context_str}

Respond with a JSON object containing:
- "reasoning": Your explanation of the decomposition strategy
- "tickets": Array of ticket objects, each with:
  - "objective": What this ticket should accomplish
  - "dependencies": Array of ticket indices that must complete first (e.g., ["0", "1"])
  - "outputs": Array of expected output artifact names
  - "tags": Array of routing tags
  - "context": Optional additional context object"""

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        try:
            result = await self.call_llm_structured(
                messages,
                PlannerOutput,
                temperature=0.3,
            )

            # Convert to DecompositionPlan, resolving dependencies
            tickets = self._resolve_dependencies(result.tickets)

            return DecompositionPlan(
                tickets=tickets,
                reasoning=result.reasoning,
            )

        except Exception as e:
            # Try once more with simpler prompt
            raise ValueError(f"Failed to parse planner output: {e}")

    def _resolve_dependencies(self, tickets: list[TicketPlan]) -> list[TicketPlan]:
        """
        Resolve dependency references from indices to stable IDs.

        For now, we use "T-INDEX" as placeholders that will be resolved
        when tickets are actually created.
        """
        resolved = []
        for i, ticket in enumerate(tickets):
            # Convert index-based dependencies to placeholder IDs
            new_deps = []
            for dep in ticket.dependencies:
                try:
                    idx = int(dep)
                    if 0 <= idx < len(tickets) and idx != i:
                        new_deps.append(f"DEP-{idx}")
                except (ValueError, TypeError):
                    # Already a string ID, keep as-is
                    new_deps.append(dep)

            resolved.append(TicketPlan(
                objective=ticket.objective,
                dependencies=new_deps,
                outputs=ticket.outputs,
                tags=ticket.tags,
                context=ticket.context,
            ))

        return resolved

    def _fallback_decomposition(self, root_task: str) -> DecompositionPlan:
        """
        Fallback rule-based decomposition when LLM fails.

        Uses a simple Plan -> Execute -> Verify -> Deliver scaffold.
        """
        # Detect task type from keywords
        task_lower = root_task.lower()

        if any(kw in task_lower for kw in ["implement", "code", "function", "class", "api", "test"]):
            tickets = [
                TicketPlan(
                    objective=f"Design the solution approach for: {root_task}",
                    tags=["planning"],
                    outputs=["design_doc.md"],
                ),
                TicketPlan(
                    objective=f"Implement the solution: {root_task}",
                    dependencies=["DEP-0"],
                    tags=["code", "implementation"],
                    outputs=["implementation"],
                ),
                TicketPlan(
                    objective="Write tests for the implementation",
                    dependencies=["DEP-1"],
                    tags=["code", "testing"],
                    outputs=["tests"],
                ),
                TicketPlan(
                    objective="Review and finalize the deliverables",
                    dependencies=["DEP-2"],
                    tags=["planning", "review"],
                    outputs=["final_output"],
                ),
            ]
        elif any(kw in task_lower for kw in ["data", "csv", "analyze", "clean", "dataset"]):
            tickets = [
                TicketPlan(
                    objective=f"Analyze and understand the data for: {root_task}",
                    tags=["data", "analysis"],
                    outputs=["data_analysis.md"],
                ),
                TicketPlan(
                    objective="Clean and prepare the data",
                    dependencies=["DEP-0"],
                    tags=["data", "cleaning"],
                    outputs=["cleaned_data"],
                ),
                TicketPlan(
                    objective="Generate required outputs and summaries",
                    dependencies=["DEP-1"],
                    tags=["data", "aggregation"],
                    outputs=["results"],
                ),
            ]
        elif any(kw in task_lower for kw in ["plan", "schedule", "event", "budget", "trip"]):
            tickets = [
                TicketPlan(
                    objective=f"Research and gather requirements for: {root_task}",
                    tags=["planning", "research"],
                    outputs=["requirements.md"],
                ),
                TicketPlan(
                    objective="Create detailed plan with timeline",
                    dependencies=["DEP-0"],
                    tags=["planning", "schedule"],
                    outputs=["plan.md"],
                ),
                TicketPlan(
                    objective="Review and finalize the plan",
                    dependencies=["DEP-1"],
                    tags=["planning", "review"],
                    outputs=["final_plan.md"],
                ),
            ]
        else:
            # Generic decomposition
            tickets = [
                TicketPlan(
                    objective=f"Analyze and plan approach for: {root_task}",
                    tags=["planning"],
                    outputs=["approach.md"],
                ),
                TicketPlan(
                    objective=f"Execute the main work for: {root_task}",
                    dependencies=["DEP-0"],
                    tags=["execution"],
                    outputs=["output"],
                ),
                TicketPlan(
                    objective="Review and deliver final results",
                    dependencies=["DEP-1"],
                    tags=["planning", "review"],
                    outputs=["final_output"],
                ),
            ]

        return DecompositionPlan(
            tickets=tickets,
            reasoning="Fallback decomposition using standard task scaffold",
        )

