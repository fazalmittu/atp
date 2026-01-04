"""TicketStore - Database abstraction for ATP state management."""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import EventModel, RunModel, TicketModel
from .session import DatabaseManager

from core.types import (
    EventType,
    RunConfig,
    RunMetrics,
    RunSummary,
    Ticket,
    TicketMetrics,
    TicketResult,
    TicketStatus,
)


def _now_iso() -> str:
    """Get current timestamp in ISO format."""
    return datetime.utcnow().isoformat()


def _gen_event_id() -> str:
    """Generate a unique event ID."""
    return f"E-{uuid.uuid4().hex[:12]}"


class TicketStore:
    """Database abstraction for tickets, runs, and events."""

    def __init__(self, db_path: Path | str):
        self.db = DatabaseManager(db_path)
        self._ticket_counter: dict[str, int] = {}  # run_id -> counter

    def _next_ticket_id(self, run_id: str) -> str:
        """Generate the next ticket ID for a run."""
        if run_id not in self._ticket_counter:
            # Count existing tickets for this run
            with self.db.session() as session:
                count = session.query(TicketModel).filter_by(run_id=run_id).count()
                self._ticket_counter[run_id] = count
        self._ticket_counter[run_id] += 1
        return f"T-{self._ticket_counter[run_id]:04d}"

    # === Run Operations ===

    def create_run(
        self,
        run_id: str,
        mode: str,
        task_name: str,
        config: RunConfig,
    ) -> None:
        """Create a new run record."""
        with self.db.session() as session:
            run = RunModel(
                run_id=run_id,
                mode=mode,
                task_name=task_name,
                created_at=_now_iso(),
                config_json=config.model_dump_json(),
            )
            session.add(run)

        self.log_event(run_id, EventType.RUN_CREATED, {"mode": mode, "task_name": task_name})

    def finish_run(self, run_id: str, final_status: str, summary: RunSummary) -> None:
        """Mark a run as finished with summary."""
        with self.db.session() as session:
            run = session.query(RunModel).filter_by(run_id=run_id).first()
            if run:
                run.final_status = final_status
                run.summary_json = summary.model_dump_json()

        event_type = EventType.RUN_COMPLETED if summary.success else EventType.RUN_FAILED
        self.log_event(run_id, event_type, {"final_status": final_status})

    def get_run(self, run_id: str) -> Optional[RunModel]:
        """Get a run by ID."""
        with self.db.session() as session:
            return session.query(RunModel).filter_by(run_id=run_id).first()

    def get_run_summary(self, run_id: str) -> Optional[RunSummary]:
        """Get the run summary if available."""
        with self.db.session() as session:
            run = session.query(RunModel).filter_by(run_id=run_id).first()
            if run and run.summary_json:
                return RunSummary.model_validate_json(run.summary_json)
            return None

    # === Ticket Operations ===

    def _ticket_from_model(self, model: TicketModel) -> Ticket:
        """Convert a TicketModel to a Ticket."""
        return Ticket(
            ticket_id=model.ticket_id,
            run_id=model.run_id,
            parent_id=model.parent_id,
            objective=model.objective,
            status=TicketStatus(model.status),
            dependencies=json.loads(model.dependencies_json),
            assigned_agent=model.assigned_agent,
            inputs=json.loads(model.inputs_json),
            outputs=json.loads(model.outputs_json),
            artifacts=json.loads(model.artifacts_json),
            confidence=model.confidence,
            failure_reason=model.failure_reason,
            tags=json.loads(model.tags_json),
            context=json.loads(model.context_json),
            metrics=TicketMetrics.model_validate(json.loads(model.metrics_json)),
            created_at=datetime.fromisoformat(model.created_at),
            updated_at=datetime.fromisoformat(model.updated_at),
        )

    def create_ticket(self, ticket: Ticket) -> str:
        """Create a new ticket. Returns the ticket_id."""
        # Assign ID if not set
        if not ticket.ticket_id or ticket.ticket_id == "":
            ticket.ticket_id = self._next_ticket_id(ticket.run_id)

        now = _now_iso()
        with self.db.session() as session:
            model = TicketModel(
                ticket_id=ticket.ticket_id,
                run_id=ticket.run_id,
                parent_id=ticket.parent_id,
                objective=ticket.objective,
                status=ticket.status.value,
                dependencies_json=json.dumps(ticket.dependencies),
                assigned_agent=ticket.assigned_agent,
                inputs_json=json.dumps(ticket.inputs),
                outputs_json=json.dumps(ticket.outputs),
                artifacts_json=json.dumps(ticket.artifacts),
                confidence=ticket.confidence,
                failure_reason=ticket.failure_reason,
                tags_json=json.dumps(ticket.tags),
                context_json=json.dumps(ticket.context),
                metrics_json=ticket.metrics.model_dump_json(),
                created_at=now,
                updated_at=now,
            )
            session.add(model)

        self.log_event(
            ticket.run_id,
            EventType.TICKET_CREATED,
            {"objective": ticket.objective[:200], "parent_id": ticket.parent_id},
            ticket_id=ticket.ticket_id,
        )
        return ticket.ticket_id

    def get_ticket(self, ticket_id: str) -> Optional[Ticket]:
        """Get a ticket by ID."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                return self._ticket_from_model(model)
            return None

    def list_tickets(self, run_id: str) -> list[Ticket]:
        """List all tickets for a run."""
        with self.db.session() as session:
            models = session.query(TicketModel).filter_by(run_id=run_id).all()
            return [self._ticket_from_model(m) for m in models]

    def list_runnable_tickets(self, run_id: str) -> list[Ticket]:
        """List tickets that are ready to run (OPEN with all deps DONE)."""
        with self.db.session() as session:
            # Get all OPEN tickets
            open_tickets = (
                session.query(TicketModel)
                .filter_by(run_id=run_id, status=TicketStatus.OPEN.value)
                .all()
            )

            # Get all DONE ticket IDs for this run
            done_ids = {
                t.ticket_id
                for t in session.query(TicketModel.ticket_id)
                .filter_by(run_id=run_id, status=TicketStatus.DONE.value)
                .all()
            }

            runnable = []
            for model in open_tickets:
                deps = json.loads(model.dependencies_json)
                if all(dep in done_ids for dep in deps):
                    runnable.append(self._ticket_from_model(model))

            return runnable

    def mark_in_progress(self, ticket_id: str, assigned_agent: str) -> None:
        """Mark a ticket as in progress and assign an agent."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                model.status = TicketStatus.IN_PROGRESS.value
                model.assigned_agent = assigned_agent
                model.updated_at = _now_iso()
                run_id = model.run_id

        self.log_event(
            run_id,
            EventType.TICKET_ASSIGNED,
            {"agent": assigned_agent},
            ticket_id=ticket_id,
        )

    def mark_done(self, ticket_id: str, result: TicketResult) -> None:
        """Mark a ticket as done with its result."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                model.status = TicketStatus.DONE.value
                model.artifacts_json = json.dumps(result.artifacts)
                model.confidence = result.confidence
                model.metrics_json = result.metrics.model_dump_json()
                model.updated_at = _now_iso()
                run_id = model.run_id

        self.log_event(
            run_id,
            EventType.TICKET_DONE,
            {"confidence": result.confidence, "artifacts": result.artifacts},
            ticket_id=ticket_id,
        )

    def mark_failed(
        self,
        ticket_id: str,
        reason: str,
        result: Optional[TicketResult] = None,
    ) -> None:
        """Mark a ticket as failed with a reason."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                model.status = TicketStatus.FAILED.value
                model.failure_reason = reason
                model.updated_at = _now_iso()
                if result:
                    model.artifacts_json = json.dumps(result.artifacts)
                    model.confidence = result.confidence
                    model.metrics_json = result.metrics.model_dump_json()
                run_id = model.run_id

        self.log_event(
            run_id,
            EventType.TICKET_FAILED,
            {"reason": reason},
            ticket_id=ticket_id,
        )

    def mark_canceled(self, ticket_id: str, reason: str = "Canceled") -> None:
        """Mark a ticket as canceled."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                model.status = TicketStatus.CANCELED.value
                model.failure_reason = reason
                model.updated_at = _now_iso()
                run_id = model.run_id

        self.log_event(
            run_id,
            EventType.TICKET_CANCELED,
            {"reason": reason},
            ticket_id=ticket_id,
        )

    def update_ticket_metrics(self, ticket_id: str, metrics: TicketMetrics) -> None:
        """Update the metrics for a ticket."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                model.metrics_json = metrics.model_dump_json()
                model.updated_at = _now_iso()

    def increment_repair_attempts(self, ticket_id: str) -> int:
        """Increment repair attempts for a ticket. Returns new count."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                metrics = TicketMetrics.model_validate(json.loads(model.metrics_json))
                metrics.repair_attempts += 1
                model.metrics_json = metrics.model_dump_json()
                model.updated_at = _now_iso()
                return metrics.repair_attempts
        return 0

    def reopen_ticket(self, ticket_id: str) -> None:
        """Reopen a failed ticket for retry."""
        with self.db.session() as session:
            model = session.query(TicketModel).filter_by(ticket_id=ticket_id).first()
            if model:
                model.status = TicketStatus.OPEN.value
                model.failure_reason = None
                model.updated_at = _now_iso()
                run_id = model.run_id

        self.log_event(run_id, EventType.TICKET_REPAIRED, {}, ticket_id=ticket_id)

    def get_run_metrics(self, run_id: str) -> RunMetrics:
        """Calculate aggregate metrics for a run."""
        with self.db.session() as session:
            tickets = session.query(TicketModel).filter_by(run_id=run_id).all()

            metrics = RunMetrics(num_tickets=len(tickets))

            for t in tickets:
                if t.status == TicketStatus.DONE.value:
                    metrics.tickets_done += 1
                elif t.status == TicketStatus.FAILED.value:
                    metrics.tickets_failed += 1
                elif t.status == TicketStatus.CANCELED.value:
                    metrics.tickets_canceled += 1

                t_metrics = TicketMetrics.model_validate(json.loads(t.metrics_json))
                metrics.total_tool_calls += t_metrics.tool_calls
                metrics.total_tokens_in += t_metrics.tokens_in
                metrics.total_tokens_out += t_metrics.tokens_out
                metrics.total_llm_calls += t_metrics.llm_calls
                metrics.total_repairs += t_metrics.repair_attempts

            # Calculate DAG depth and branching factor
            if tickets:
                # Build parent-child relationships
                children: dict[str | None, list[str]] = {}
                for t in tickets:
                    parent = t.parent_id
                    if parent not in children:
                        children[parent] = []
                    children[parent].append(t.ticket_id)

                # Calculate depth via BFS
                def get_depth(ticket_id: str | None, depth: int = 0) -> int:
                    if ticket_id not in children or not children[ticket_id]:
                        return depth
                    return max(get_depth(c, depth + 1) for c in children[ticket_id])

                metrics.dag_depth = get_depth(None)

                # Avg branching factor
                branching_counts = [len(c) for c in children.values() if c]
                if branching_counts:
                    metrics.avg_branching_factor = sum(branching_counts) / len(branching_counts)

            return metrics

    # === Event Operations ===

    def log_event(
        self,
        run_id: str,
        event_type: EventType,
        payload: dict,
        ticket_id: Optional[str] = None,
    ) -> str:
        """Log an event. Returns the event_id."""
        event_id = _gen_event_id()
        with self.db.session() as session:
            event = EventModel(
                event_id=event_id,
                run_id=run_id,
                ticket_id=ticket_id,
                ts=_now_iso(),
                event_type=event_type.value,
                payload_json=json.dumps(payload),
            )
            session.add(event)
        return event_id

    def list_events(
        self,
        run_id: str,
        limit: int = 100,
        offset: int = 0,
        ticket_id: Optional[str] = None,
    ) -> list[dict]:
        """List events for a run."""
        with self.db.session() as session:
            query = session.query(EventModel).filter_by(run_id=run_id)
            if ticket_id:
                query = query.filter_by(ticket_id=ticket_id)
            query = query.order_by(EventModel.ts.asc()).offset(offset).limit(limit)

            return [
                {
                    "event_id": e.event_id,
                    "run_id": e.run_id,
                    "ticket_id": e.ticket_id,
                    "ts": e.ts,
                    "type": e.event_type,
                    "payload": json.loads(e.payload_json),
                }
                for e in query.all()
            ]

