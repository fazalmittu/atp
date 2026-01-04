"""Plan Agent - Handles planning and organizational tasks."""

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from agents.base import Agent
from core.types import (
    LLMMessage,
    Ticket,
    TicketResult,
)

if TYPE_CHECKING:
    from core.tool_runtime import ToolRuntime


class PlanOutput(BaseModel):
    """Structured output from the plan agent."""

    reasoning: str = Field(..., description="Explanation of the planning approach")
    documents: list[dict] = Field(
        ...,
        description="List of documents to create. Each has 'path' and 'content'",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence in the plan",
    )
    notes: str = Field(default="", description="Additional notes")


class PlanAgent(Agent):
    """
    Agent that handles planning and organizational tasks.

    Capabilities:
    - Create schedules and timelines
    - Develop budgets
    - Write checklists and action plans
    - Research and summarize
    - Create documentation
    """

    name = "plan"
    description = "Handles planning, scheduling, budgeting, and organizational tasks"
    tags = ["planning", "schedule", "budget", "logistics", "research", "documentation", "agenda", "venue", "trip", "event"]

    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """Execute a planning task."""
        self.reset_metrics()

        # Read any input files
        input_contents = {}
        for input_path in ticket.inputs:
            try:
                content = await tool_runtime.read_file(input_path)
                input_contents[input_path] = content
                self.record_tool_call()
            except FileNotFoundError:
                pass

        # Build the prompt
        system_prompt = self._build_system_prompt(ticket)
        user_prompt = self._build_user_prompt(ticket, input_contents)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        try:
            result = await self.call_llm_structured(
                messages,
                PlanOutput,
                temperature=0.4,
            )

            # Write the documents
            artifacts = []
            errors = []

            for doc in result.documents:
                path = doc.get("path", "")
                content = doc.get("content", "")

                if not path:
                    continue

                try:
                    await tool_runtime.write_file(path, content)
                    artifacts.append(path)
                    self.record_tool_call()
                except Exception as e:
                    errors.append(f"Failed to write {path}: {e}")

            return TicketResult(
                artifacts=artifacts,
                confidence=result.confidence if not errors else result.confidence * 0.8,
                errors=errors,
                notes=result.notes,
                metrics=self.get_metrics(),
            )

        except Exception as e:
            return TicketResult(
                artifacts=[],
                confidence=0.0,
                errors=[f"Plan agent failed: {str(e)}"],
                metrics=self.get_metrics(),
            )

    def _build_system_prompt(self, ticket: Ticket) -> str:
        return f"""You are an expert planner and organizer working on a planning task.

Your task objective: {ticket.objective}

Guidelines:
1. Be thorough and comprehensive
2. Use clear structure with headers and sections
3. Include actionable items where appropriate
4. Consider constraints and tradeoffs
5. Provide specific, concrete recommendations
6. Use markdown formatting for documents

You must respond with a JSON object containing:
- "reasoning": Your approach to the planning task
- "documents": Array of objects with "path" and "content" for each document
- "confidence": Your confidence in the plan (0.0-1.0)
- "notes": Any additional notes or caveats"""

    def _build_user_prompt(
        self,
        ticket: Ticket,
        input_contents: dict[str, str],
    ) -> str:
        parts = [f"**Objective:** {ticket.objective}"]

        if ticket.outputs:
            parts.append(f"**Expected Outputs:** {', '.join(ticket.outputs)}")

        if input_contents:
            parts.append("\n**Reference Materials:**")
            for path, content in input_contents.items():
                truncated = content[:3000] + "..." if len(content) > 3000 else content
                parts.append(f"\n### {path}\n```\n{truncated}\n```")

        if ticket.context:
            parts.append(f"\n**Additional Context:** {json.dumps(ticket.context)}")

        parts.append("\nPlease create the required plan/documentation.")

        return "\n".join(parts)

