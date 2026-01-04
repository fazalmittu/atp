"""ATP Engine - Main execution loop for multi-agent ticket processing."""

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from agents.base import Agent, AgentRegistry, registry
from agents.code_agent import CodeAgent
from agents.data_agent import DataAgent
from agents.generalist_agent import GeneralistAgent
from agents.plan_agent import PlanAgent
from agents.planner_agent import PlannerAgent
from agents.repair_agent import RepairAgent, RepairPlan

from core.router import Router
from core.supervisor import Supervisor
from core.tool_runtime import ToolRuntime
from core.types import (
    DecompositionPlan,
    EventType,
    RunConfig,
    RunMode,
    RunSummary,
    Ticket,
    TicketMetrics,
    TicketPlan,
    TicketResult,
    TicketStatus,
)
from core.verifier import Verifier

from db.store import TicketStore

if TYPE_CHECKING:
    from llm.client import LLMClient


def generate_run_id() -> str:
    """Generate a unique run ID."""
    timestamp = int(time.time())
    suffix = uuid.uuid4().hex[:6]
    return f"run-{timestamp}-{suffix}"


class ATPEngine:
    """
    Main ATP engine that orchestrates multi-agent task execution.

    The engine:
    1. Takes a root task and optional inputs
    2. Uses PlannerAgent to decompose into tickets
    3. Routes tickets to specialized agents
    4. Executes tickets concurrently
    5. Verifies results and repairs failures
    6. Produces final artifacts
    """

    def __init__(
        self,
        llm: "LLMClient",
        config: RunConfig,
        runs_dir: Path = Path("runs"),
    ):
        self.llm = llm
        self.config = config
        self.runs_dir = runs_dir

        # Initialize components
        self.router = Router()
        self.verifier = Verifier(confidence_threshold=config.confidence_threshold)
        self.repair_agent = RepairAgent(llm)

        # Will be initialized per-run
        self.store: Optional[TicketStore] = None
        self.supervisor: Optional[Supervisor] = None
        self.tool_runtime: Optional[ToolRuntime] = None

        # Setup agent registry
        self._setup_agents()

    def _setup_agents(self) -> None:
        """Register all agents."""
        registry.register_instance(PlannerAgent(self.llm))
        registry.register_instance(CodeAgent(self.llm))
        registry.register_instance(PlanAgent(self.llm))
        registry.register_instance(DataAgent(self.llm))
        registry.register_instance(GeneralistAgent(self.llm))
        registry.register_instance(self.repair_agent)

    async def run(
        self,
        task: str,
        task_name: str = "untitled",
        inputs: list[str] | None = None,
        mode: RunMode = "atp",
    ) -> RunSummary:
        """
        Execute a task.

        Args:
            task: The root task description
            task_name: Name for the task (for logging)
            inputs: Optional list of input file paths
            mode: "atp" for multi-agent, "mono" for single agent

        Returns:
            RunSummary with results and metrics
        """
        run_id = generate_run_id()
        inputs = inputs or []

        # Setup run directory
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        workspace_dir = run_dir / "workspace"
        workspace_dir.mkdir(exist_ok=True)
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(exist_ok=True)

        # Copy input files to workspace
        for input_path in inputs:
            src = Path(input_path)
            if src.exists():
                dst = workspace_dir / src.name
                dst.write_bytes(src.read_bytes())

        # Initialize components
        self.store = TicketStore(run_dir / "run.db")
        self.supervisor = Supervisor(self.store)
        self.tool_runtime = ToolRuntime(
            workspace_dir=workspace_dir,
            allowlist=self.config.tool_allowlist or None,
            timeout_s=self.config.tool_timeout_s,
            on_tool_call=lambda r: self._log_tool_call(run_id, r),
        )

        # Create run record
        self.store.create_run(run_id, mode, task_name, self.config)
        self.supervisor.init_run(run_id, self.config)

        try:
            if mode == "mono":
                summary = await self._run_mono(run_id, task, task_name, inputs)
            else:
                summary = await self._run_atp(run_id, task, task_name, inputs)

            # Finalize run
            self.store.finish_run(run_id, summary.final_status, summary)

            # Write summary to file
            summary_path = run_dir / "summary.json"
            summary_path.write_text(summary.model_dump_json(indent=2))

            return summary

        except Exception as e:
            error_msg = str(e)
            summary = self.supervisor.create_summary(
                run_id, task_name, mode, success=False, error=error_msg
            )
            self.store.finish_run(run_id, "error", summary)
            return summary

        finally:
            self.supervisor.cleanup(run_id)

    async def _run_mono(
        self,
        run_id: str,
        task: str,
        task_name: str,
        inputs: list[str],
    ) -> RunSummary:
        """Run in mono mode - single agent handles entire task."""
        # Create a single root ticket
        root_ticket = Ticket(
            ticket_id="",
            run_id=run_id,
            objective=task,
            inputs=[Path(p).name for p in inputs],
            tags=["general"],
        )
        ticket_id = self.store.create_ticket(root_ticket)
        root_ticket.ticket_id = ticket_id

        # Execute with generalist agent
        agent = registry.get("generalist")
        if not agent:
            raise RuntimeError("Generalist agent not registered")

        self.store.mark_in_progress(ticket_id, "generalist")

        result = await agent.execute(root_ticket, self.tool_runtime)

        # Verify
        passed, reasons = await self.verifier.validate(
            root_ticket, result, self.tool_runtime
        )

        if passed:
            self.store.mark_done(ticket_id, result)
            return self.supervisor.create_summary(
                run_id, task_name, "mono", success=True
            )
        else:
            self.store.mark_failed(ticket_id, "; ".join(reasons), result)
            return self.supervisor.create_summary(
                run_id, task_name, "mono", success=False, error="; ".join(reasons)
            )

    async def _run_atp(
        self,
        run_id: str,
        task: str,
        task_name: str,
        inputs: list[str],
    ) -> RunSummary:
        """Run in ATP mode - decompose and coordinate multiple agents."""
        # Phase 1: Planning
        plan = await self._create_plan(run_id, task, inputs)

        # Phase 2: Create tickets from plan
        ticket_ids = await self._create_tickets_from_plan(run_id, plan, inputs)

        if not ticket_ids:
            return self.supervisor.create_summary(
                run_id, task_name, "atp", success=False, error="Planning produced no tickets"
            )

        # Phase 3: Execution loop
        await self._execution_loop(run_id)

        # Phase 4: Determine success
        should_term, reason = self.supervisor.should_terminate(run_id)
        success = "success" in reason.lower() or "completed" in reason.lower()

        return self.supervisor.create_summary(
            run_id, task_name, "atp", success=success, error=None if success else reason
        )

    async def _create_plan(
        self,
        run_id: str,
        task: str,
        inputs: list[str],
    ) -> DecompositionPlan:
        """Use PlannerAgent to create a ticket decomposition."""
        planner = registry.get("planner")
        if not planner:
            raise RuntimeError("Planner agent not registered")

        # Create a planning ticket
        plan_ticket = Ticket(
            ticket_id="",
            run_id=run_id,
            objective=task,
            inputs=[Path(p).name for p in inputs],
            tags=["planning"],
        )

        result = await planner.execute(plan_ticket, self.tool_runtime)

        # Parse the plan from result notes
        if result.notes:
            plan = DecompositionPlan.model_validate_json(result.notes)
            return plan

        # Fallback
        return DecompositionPlan(
            tickets=[TicketPlan(objective=task, tags=["general"])],
            reasoning="Fallback: single ticket",
        )

    async def _create_tickets_from_plan(
        self,
        run_id: str,
        plan: DecompositionPlan,
        inputs: list[str],
    ) -> list[str]:
        """Create tickets in the store from a decomposition plan."""
        ticket_ids = []
        dep_map: dict[str, str] = {}  # DEP-N -> actual ticket_id

        for i, ticket_plan in enumerate(plan.tickets):
            # Resolve dependencies
            resolved_deps = []
            for dep in ticket_plan.dependencies:
                if dep.startswith("DEP-"):
                    try:
                        idx = int(dep.split("-")[1])
                        if f"DEP-{idx}" in dep_map:
                            resolved_deps.append(dep_map[f"DEP-{idx}"])
                    except (ValueError, IndexError):
                        pass
                else:
                    resolved_deps.append(dep)

            ticket = Ticket(
                ticket_id="",
                run_id=run_id,
                parent_id=None,  # Root tickets for now
                objective=ticket_plan.objective,
                dependencies=resolved_deps,
                inputs=[Path(p).name for p in inputs] if i == 0 else [],
                outputs=ticket_plan.outputs,
                tags=ticket_plan.tags,
                context=ticket_plan.context,
            )

            ticket_id = self.store.create_ticket(ticket)
            ticket_ids.append(ticket_id)
            dep_map[f"DEP-{i}"] = ticket_id

        return ticket_ids

    async def _execution_loop(self, run_id: str) -> None:
        """Main execution loop for ATP mode."""
        semaphore = asyncio.Semaphore(self.config.max_concurrency)

        while True:
            self.supervisor.tick(run_id)

            # Check termination
            should_term, reason = self.supervisor.should_terminate(run_id)
            if should_term:
                break

            # Get runnable tickets
            runnable = self.store.list_runnable_tickets(run_id)

            if not runnable:
                # Check for deadlock
                tickets = self.store.list_tickets(run_id)
                open_tickets = [t for t in tickets if t.status == TicketStatus.OPEN]
                in_progress = [t for t in tickets if t.status == TicketStatus.IN_PROGRESS]

                if open_tickets and not in_progress:
                    # Potential deadlock
                    self.supervisor.handle_deadlock(run_id)
                    await asyncio.sleep(0.1)
                    continue
                elif not open_tickets and not in_progress:
                    # All done
                    break

                # Wait for in-progress tickets
                await asyncio.sleep(0.1)
                continue

            # Process runnable tickets concurrently
            async def process_with_semaphore(ticket: Ticket):
                async with semaphore:
                    await self._process_ticket(run_id, ticket)

            await asyncio.gather(
                *(process_with_semaphore(t) for t in runnable),
                return_exceptions=True,
            )

    async def _process_ticket(self, run_id: str, ticket: Ticket) -> None:
        """Process a single ticket."""
        # Route to agent
        agent_name = self.router.assign(ticket)
        agent = registry.get(agent_name)

        if not agent:
            agent = registry.get("generalist")
            agent_name = "generalist"

        if not agent:
            self.store.mark_failed(ticket.ticket_id, "No agent available")
            return

        # Mark in progress
        self.store.mark_in_progress(ticket.ticket_id, agent_name)

        self.store.log_event(
            run_id,
            EventType.TICKET_STARTED,
            {"agent": agent_name},
            ticket_id=ticket.ticket_id,
        )

        try:
            # Execute
            start_time = time.time()
            result = await agent.execute(ticket, self.tool_runtime)
            result.metrics.time_spent_ms = int((time.time() - start_time) * 1000)

            # Verify
            passed, reasons = await self.verifier.validate(
                ticket, result, self.tool_runtime
            )

            if passed:
                self.store.mark_done(ticket.ticket_id, result)
                self.store.log_event(
                    run_id,
                    EventType.VERIFICATION_PASSED,
                    {"confidence": result.confidence},
                    ticket_id=ticket.ticket_id,
                )
            else:
                self.store.log_event(
                    run_id,
                    EventType.VERIFICATION_FAILED,
                    {"reasons": reasons},
                    ticket_id=ticket.ticket_id,
                )
                await self._handle_failure(run_id, ticket, reasons, result)

        except Exception as e:
            self.store.mark_failed(ticket.ticket_id, str(e))

    async def _handle_failure(
        self,
        run_id: str,
        ticket: Ticket,
        reasons: list[str],
        result: TicketResult,
    ) -> None:
        """Handle a failed ticket verification."""
        # Check repair limits
        repair_count = self.store.increment_repair_attempts(ticket.ticket_id)

        if repair_count > self.config.max_repairs_per_ticket:
            self.store.mark_failed(
                ticket.ticket_id,
                f"Max repairs exceeded. Last failure: {'; '.join(reasons)}",
                result,
            )
            return

        if not self.supervisor.record_repair(run_id):
            self.store.mark_failed(
                ticket.ticket_id,
                f"Run repair limit exceeded. Failure: {'; '.join(reasons)}",
                result,
            )
            return

        # Get repair plan
        ticket.failure_reason = "; ".join(reasons)
        repair_result = await self.repair_agent.execute(ticket, self.tool_runtime)

        if repair_result.notes:
            try:
                repair_plan = RepairPlan.model_validate_json(repair_result.notes)

                # Handle reassignment
                new_agent = self.repair_agent.get_reassignment(repair_plan)
                if new_agent:
                    # Reopen and reassign
                    self.store.reopen_ticket(ticket.ticket_id)
                    self.store.log_event(
                        run_id,
                        EventType.REPAIR_REASSIGNED,
                        {"new_agent": new_agent},
                        ticket_id=ticket.ticket_id,
                    )
                    return

                # Handle subticket spawning
                new_tickets = self.repair_agent.extract_repair_tickets(repair_plan, ticket)
                for ticket_plan in new_tickets:
                    new_ticket = Ticket(
                        ticket_id="",
                        run_id=run_id,
                        parent_id=ticket.ticket_id,
                        objective=ticket_plan.objective,
                        dependencies=ticket_plan.dependencies,
                        outputs=ticket_plan.outputs,
                        tags=ticket_plan.tags,
                        context=ticket_plan.context,
                    )
                    self.store.create_ticket(new_ticket)
                    self.store.log_event(
                        run_id,
                        EventType.REPAIR_SPAWNED,
                        {"objective": ticket_plan.objective[:100]},
                        ticket_id=ticket.ticket_id,
                    )

                # If we spawned subtickets, mark parent as blocked
                if new_tickets:
                    self.store.mark_failed(
                        ticket.ticket_id,
                        "Spawned repair subtickets",
                        result,
                    )
                    return

                # Handle reopen
                if self.repair_agent.should_reopen(repair_plan):
                    self.store.reopen_ticket(ticket.ticket_id)
                    return

            except Exception:
                pass

        # Default: mark as failed
        self.store.mark_failed(ticket.ticket_id, "; ".join(reasons), result)

    def _log_tool_call(self, run_id: str, result) -> None:
        """Log a tool call event."""
        if self.store:
            self.store.log_event(
                run_id,
                EventType.AGENT_TOOL_CALL,
                {
                    "tool": result.tool,
                    "command": result.command[:200],
                    "success": result.success,
                    "duration_ms": result.duration_ms,
                },
            )

