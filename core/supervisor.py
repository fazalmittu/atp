"""Supervisor - Manages run lifecycle and termination."""

import time
from typing import TYPE_CHECKING

from core.types import (
    EventType,
    RunConfig,
    RunMetrics,
    RunSummary,
    TicketStatus,
)

if TYPE_CHECKING:
    from db.store import TicketStore


class SupervisorState:
    """Tracks state for a single run."""

    def __init__(self, run_id: str, config: RunConfig):
        self.run_id = run_id
        self.config = config
        self.start_time = time.time()
        self.iterations = 0
        self.total_repairs = 0
        self.deadlock_count = 0
        self.terminated = False
        self.termination_reason = ""


class Supervisor:
    """
    Manages run lifecycle, termination conditions, and global state.

    Responsibilities:
    - Track run progress and metrics
    - Detect termination conditions (success, max iterations, deadlock)
    - Handle deadlock situations
    - Produce run summaries
    """

    def __init__(self, store: "TicketStore"):
        self.store = store
        self._states: dict[str, SupervisorState] = {}

    def init_run(self, run_id: str, config: RunConfig) -> None:
        """Initialize supervision for a run."""
        self._states[run_id] = SupervisorState(run_id, config)

    def get_state(self, run_id: str) -> SupervisorState | None:
        """Get the state for a run."""
        return self._states.get(run_id)

    def tick(self, run_id: str) -> None:
        """Record an iteration tick."""
        state = self._states.get(run_id)
        if state:
            state.iterations += 1
            self.store.log_event(
                run_id,
                EventType.ITERATION_TICK,
                {"iteration": state.iterations},
            )

    def record_repair(self, run_id: str) -> bool:
        """
        Record a repair attempt.

        Returns:
            True if repair is allowed, False if max repairs exceeded
        """
        state = self._states.get(run_id)
        if not state:
            return False

        state.total_repairs += 1
        return state.total_repairs <= state.config.max_total_repairs

    def should_terminate(self, run_id: str) -> tuple[bool, str]:
        """
        Check if the run should terminate.

        Returns:
            Tuple of (should_terminate, reason)
        """
        state = self._states.get(run_id)
        if not state:
            return True, "Run not found"

        if state.terminated:
            return True, state.termination_reason

        # Check iteration limit
        if state.iterations >= state.config.max_iterations:
            state.terminated = True
            state.termination_reason = f"Max iterations ({state.config.max_iterations}) exceeded"
            return True, state.termination_reason

        # Check repair limit
        if state.total_repairs > state.config.max_total_repairs:
            state.terminated = True
            state.termination_reason = f"Max repairs ({state.config.max_total_repairs}) exceeded"
            return True, state.termination_reason

        # Check deadlock threshold
        if state.deadlock_count >= 3:
            state.terminated = True
            state.termination_reason = "Repeated deadlock detected"
            return True, state.termination_reason

        # Check completion
        is_complete, reason = self._check_completion(run_id)
        if is_complete:
            state.terminated = True
            state.termination_reason = reason
            return True, reason

        return False, ""

    def _check_completion(self, run_id: str) -> tuple[bool, str]:
        """Check if the run is complete (all tickets done or no more work)."""
        tickets = self.store.list_tickets(run_id)

        if not tickets:
            return False, ""

        # Count by status
        status_counts = {s: 0 for s in TicketStatus}
        root_tickets = []

        for t in tickets:
            status_counts[t.status] += 1
            if t.parent_id is None:
                root_tickets.append(t)

        # Success: all root tickets done and no open/in-progress work
        open_count = status_counts[TicketStatus.OPEN]
        in_progress_count = status_counts[TicketStatus.IN_PROGRESS]

        if open_count == 0 and in_progress_count == 0:
            # Check root tickets
            all_roots_done = all(t.status == TicketStatus.DONE for t in root_tickets)
            if all_roots_done:
                return True, "All root tickets completed successfully"

            # Check if any roots failed without possibility of repair
            any_root_failed = any(t.status == TicketStatus.FAILED for t in root_tickets)
            if any_root_failed:
                return True, "Root ticket(s) failed"

            # All tickets are in terminal state but not all success
            return True, "All tickets in terminal state"

        return False, ""

    def handle_deadlock(self, run_id: str) -> None:
        """Handle a deadlock situation."""
        state = self._states.get(run_id)
        if not state:
            return

        state.deadlock_count += 1

        self.store.log_event(
            run_id,
            EventType.DEADLOCK_DETECTED,
            {"deadlock_count": state.deadlock_count},
        )

        # Try to break deadlock by failing blocked tickets
        if state.deadlock_count >= 2:
            tickets = self.store.list_tickets(run_id)
            for t in tickets:
                if t.status == TicketStatus.OPEN:
                    # Check if dependencies are in terminal non-done state
                    dep_tickets = [
                        self.store.get_ticket(dep_id)
                        for dep_id in t.dependencies
                    ]
                    if any(
                        dt and dt.status in [TicketStatus.FAILED, TicketStatus.CANCELED]
                        for dt in dep_tickets
                    ):
                        self.store.mark_failed(
                            t.ticket_id,
                            "Dependency failed or canceled",
                        )

    def get_wall_time_ms(self, run_id: str) -> int:
        """Get the wall time elapsed for a run."""
        state = self._states.get(run_id)
        if state:
            return int((time.time() - state.start_time) * 1000)
        return 0

    def create_summary(
        self,
        run_id: str,
        task_name: str,
        mode: str,
        success: bool,
        error: str | None = None,
    ) -> RunSummary:
        """Create a summary for a completed run."""
        state = self._states.get(run_id)
        metrics = self.store.get_run_metrics(run_id)

        # Get root artifacts
        tickets = self.store.list_tickets(run_id)
        root_artifacts = []
        for t in tickets:
            if t.parent_id is None and t.status == TicketStatus.DONE:
                root_artifacts.extend(t.artifacts)

        if state:
            metrics.wall_time_ms = self.get_wall_time_ms(run_id)

        return RunSummary(
            run_id=run_id,
            mode=mode,
            task_name=task_name,
            final_status="success" if success else "failed",
            success=success,
            metrics=metrics,
            root_artifacts=root_artifacts,
            error=error,
        )

    def cleanup(self, run_id: str) -> None:
        """Clean up state for a completed run."""
        if run_id in self._states:
            del self._states[run_id]

