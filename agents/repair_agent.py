"""Repair Agent - Handles ticket failures by spawning subtickets or reassigning."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from agents.base import Agent
from core.types import (
    FailureReason,
    LLMMessage,
    Ticket,
    TicketPlan,
    TicketResult,
    TicketStatus,
)

if TYPE_CHECKING:
    from core.tool_runtime import ToolRuntime


class RepairAction(BaseModel):
    """A single repair action."""

    action_type: str = Field(
        ...,
        description="Type of action: 'spawn_subticket', 'reassign', 'reopen', 'escalate'",
    )
    reason: str = Field(..., description="Explanation for this action")
    new_ticket: TicketPlan | None = Field(
        default=None,
        description="New ticket to spawn (for spawn_subticket)",
    )
    new_agent: str | None = Field(
        default=None,
        description="Agent to reassign to (for reassign)",
    )


class RepairPlan(BaseModel):
    """Plan for repairing a failed ticket."""

    analysis: str = Field(..., description="Analysis of the failure")
    actions: list[RepairAction] = Field(..., description="Repair actions to take")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class RepairAgent(Agent):
    """
    Agent that repairs failed tickets.

    Strategies:
    - Spawn subtickets to break down the problem
    - Reassign to a different agent type
    - Reopen with modified context
    - Escalate (mark as unrecoverable)
    """

    name = "repair"
    description = "Repairs failed tickets through subtickets, reassignment, or replanning"
    tags = ["repair", "recovery", "failure"]

    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """
        Analyze a failed ticket and propose repairs.

        The repair plan is returned in the notes field.
        """
        self.reset_metrics()

        repair_plan = await self.propose_repairs(ticket)

        return TicketResult(
            artifacts=[],
            confidence=repair_plan.confidence,
            notes=repair_plan.model_dump_json(),
            metrics=self.get_metrics(),
        )

    async def propose_repairs(self, failed_ticket: Ticket) -> RepairPlan:
        """
        Analyze a failed ticket and propose repair actions.

        Args:
            failed_ticket: The ticket that failed

        Returns:
            RepairPlan with analysis and proposed actions
        """
        # Categorize the failure
        failure_category = self._categorize_failure(failed_ticket)

        # For simple failures, use rule-based repairs
        if failure_category in [FailureReason.LOW_CONFIDENCE, FailureReason.TIMEOUT]:
            return self._rule_based_repair(failed_ticket, failure_category)

        # For complex failures, use LLM
        system_prompt = """You are a repair agent analyzing failed tasks.

Your job is to propose repair actions for a failed ticket.

Available repair actions:
1. "spawn_subticket": Create a new subtask to address a specific part of the problem
2. "reassign": Reassign the ticket to a different agent type
3. "reopen": Retry the same ticket with modified context
4. "escalate": Mark as unrecoverable (use sparingly)

Consider:
- What specifically went wrong?
- Can the problem be broken into smaller pieces?
- Would a different agent type be more suitable?
- Is there missing context or input?

Respond with JSON containing:
- "analysis": Your analysis of what went wrong
- "actions": Array of repair actions
- "confidence": Your confidence in this repair plan (0.0-1.0)"""

        user_prompt = f"""Analyze this failed ticket and propose repairs:

**Objective:** {failed_ticket.objective}

**Assigned Agent:** {failed_ticket.assigned_agent}

**Failure Reason:** {failed_ticket.failure_reason}

**Tags:** {', '.join(failed_ticket.tags)}

**Context:** {failed_ticket.context}

**Repair Attempts So Far:** {failed_ticket.metrics.repair_attempts}

What repair actions should we take?"""

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        try:
            plan = await self.call_llm_structured(
                messages,
                RepairPlan,
                temperature=0.3,
            )
            return plan

        except Exception:
            # Fallback to rule-based
            return self._rule_based_repair(failed_ticket, failure_category)

    def _categorize_failure(self, ticket: Ticket) -> FailureReason:
        """Categorize the failure based on available information."""
        reason = ticket.failure_reason or ""
        reason_lower = reason.lower()

        if "confidence" in reason_lower or ticket.confidence < 0.5:
            return FailureReason.LOW_CONFIDENCE
        if "timeout" in reason_lower:
            return FailureReason.TIMEOUT
        if "artifact" in reason_lower or "missing" in reason_lower:
            return FailureReason.MISSING_ARTIFACT
        if "verification" in reason_lower:
            return FailureReason.VERIFICATION_FAILED
        if "tool" in reason_lower or "command" in reason_lower:
            return FailureReason.TOOL_ERROR
        if "parse" in reason_lower or "json" in reason_lower:
            return FailureReason.PARSE_ERROR
        if "dependency" in reason_lower:
            return FailureReason.DEPENDENCY_INVALID

        return FailureReason.VERIFICATION_FAILED

    def _rule_based_repair(
        self,
        ticket: Ticket,
        category: FailureReason,
    ) -> RepairPlan:
        """Generate a repair plan using rules."""
        actions = []

        if category == FailureReason.LOW_CONFIDENCE:
            # Try breaking into smaller pieces
            actions.append(RepairAction(
                action_type="spawn_subticket",
                reason="Breaking down into smaller, more focused task",
                new_ticket=TicketPlan(
                    objective=f"Carefully analyze and complete: {ticket.objective[:100]}",
                    tags=ticket.tags,
                    outputs=ticket.outputs,
                    context={"original_ticket": ticket.ticket_id, "retry": True},
                ),
            ))

        elif category == FailureReason.TIMEOUT:
            # Reassign to a simpler approach
            actions.append(RepairAction(
                action_type="reopen",
                reason="Retry with extended timeout and simpler approach",
            ))

        elif category == FailureReason.MISSING_ARTIFACT:
            # Spawn subtask to create the artifact
            actions.append(RepairAction(
                action_type="spawn_subticket",
                reason="Create missing artifacts",
                new_ticket=TicketPlan(
                    objective=f"Create required artifacts for: {ticket.objective[:100]}",
                    tags=ticket.tags,
                    outputs=ticket.outputs,
                ),
            ))

        elif category == FailureReason.TOOL_ERROR:
            # Try different approach or reassign
            if ticket.assigned_agent == "code":
                actions.append(RepairAction(
                    action_type="reassign",
                    reason="Try with generalist agent",
                    new_agent="generalist",
                ))
            else:
                actions.append(RepairAction(
                    action_type="reopen",
                    reason="Retry with different tool strategy",
                ))

        elif category == FailureReason.VERIFICATION_FAILED:
            # Spawn verification fix subticket
            actions.append(RepairAction(
                action_type="spawn_subticket",
                reason="Fix verification issues",
                new_ticket=TicketPlan(
                    objective=f"Fix and complete: {ticket.objective[:100]}",
                    tags=ticket.tags + ["fix", "verification"],
                    outputs=ticket.outputs,
                    context={"fix_verification": True, "original_failure": ticket.failure_reason},
                ),
            ))

        else:
            # Default: try reassignment first
            new_agent = "generalist" if ticket.assigned_agent != "generalist" else "plan"
            actions.append(RepairAction(
                action_type="reassign",
                reason=f"Try with {new_agent} agent",
                new_agent=new_agent,
            ))

        return RepairPlan(
            analysis=f"Rule-based repair for {category.value} failure",
            actions=actions,
            confidence=0.6,
        )

    def extract_repair_tickets(self, plan: RepairPlan, failed_ticket: Ticket) -> list[TicketPlan]:
        """Extract new tickets to spawn from a repair plan."""
        new_tickets = []

        for action in plan.actions:
            if action.action_type == "spawn_subticket" and action.new_ticket:
                ticket_plan = action.new_ticket
                # Ensure dependencies include the failed ticket's dependencies
                ticket_plan.dependencies = list(set(
                    ticket_plan.dependencies + failed_ticket.dependencies
                ))
                new_tickets.append(ticket_plan)

        return new_tickets

    def get_reassignment(self, plan: RepairPlan) -> str | None:
        """Get the agent to reassign to, if any."""
        for action in plan.actions:
            if action.action_type == "reassign" and action.new_agent:
                return action.new_agent
        return None

    def should_reopen(self, plan: RepairPlan) -> bool:
        """Check if the plan recommends reopening the ticket."""
        return any(action.action_type == "reopen" for action in plan.actions)

    def should_escalate(self, plan: RepairPlan) -> bool:
        """Check if the plan recommends escalation."""
        return any(action.action_type == "escalate" for action in plan.actions)

