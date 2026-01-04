"""ATP Core Types - Ticket, TicketResult, and related models."""

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# === Enums ===


class TicketStatus(str, Enum):
    """Status of a ticket in the ATP system."""

    OPEN = "OPEN"
    IN_PROGRESS = "IN_PROGRESS"
    BLOCKED = "BLOCKED"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELED = "CANCELED"


class EventType(str, Enum):
    """Types of events logged in the ATP system."""

    # Run lifecycle
    RUN_CREATED = "RUN_CREATED"
    RUN_COMPLETED = "RUN_COMPLETED"
    RUN_FAILED = "RUN_FAILED"

    # Ticket lifecycle
    TICKET_CREATED = "TICKET_CREATED"
    TICKET_ASSIGNED = "TICKET_ASSIGNED"
    TICKET_STARTED = "TICKET_STARTED"
    TICKET_VERIFIED = "TICKET_VERIFIED"
    TICKET_DONE = "TICKET_DONE"
    TICKET_FAILED = "TICKET_FAILED"
    TICKET_REPAIRED = "TICKET_REPAIRED"
    TICKET_CANCELED = "TICKET_CANCELED"

    # Agent actions
    AGENT_LLM_CALL = "AGENT_LLM_CALL"
    AGENT_TOOL_CALL = "AGENT_TOOL_CALL"

    # Verification
    VERIFICATION_PASSED = "VERIFICATION_PASSED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"

    # Repair
    REPAIR_SPAWNED = "REPAIR_SPAWNED"
    REPAIR_REASSIGNED = "REPAIR_REASSIGNED"

    # System
    DEADLOCK_DETECTED = "DEADLOCK_DETECTED"
    ITERATION_TICK = "ITERATION_TICK"


class FailureReason(str, Enum):
    """Taxonomy of failure reasons for tickets."""

    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    MISSING_ARTIFACT = "MISSING_ARTIFACT"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    TOOL_ERROR = "TOOL_ERROR"
    DEPENDENCY_INVALID = "DEPENDENCY_INVALID"
    TIMEOUT = "TIMEOUT"
    LLM_ERROR = "LLM_ERROR"
    PARSE_ERROR = "PARSE_ERROR"
    MAX_REPAIRS_EXCEEDED = "MAX_REPAIRS_EXCEEDED"


RunMode = Literal["mono", "atp"]


# === Metrics ===


class TicketMetrics(BaseModel):
    """Metrics collected during ticket execution."""

    time_spent_ms: int = 0
    iterations: int = 0
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    repair_attempts: int = 0


class RunMetrics(BaseModel):
    """Metrics collected for an entire run."""

    wall_time_ms: int = 0
    num_tickets: int = 0
    tickets_done: int = 0
    tickets_failed: int = 0
    tickets_canceled: int = 0
    total_tool_calls: int = 0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_llm_calls: int = 0
    total_repairs: int = 0
    dag_depth: int = 0
    avg_branching_factor: float = 0.0


# === Core Models ===


class Ticket(BaseModel):
    """Atomic unit of work in the ATP system."""

    ticket_id: str = Field(..., description="Unique ticket ID (e.g., T-0001)")
    run_id: str = Field(..., description="ID of the run this ticket belongs to")
    parent_id: Optional[str] = Field(default=None, description="Parent ticket ID for decomposition")

    objective: str = Field(..., description="What this ticket should accomplish")
    status: TicketStatus = Field(default=TicketStatus.OPEN)

    dependencies: list[str] = Field(default_factory=list, description="Ticket IDs that must complete first")
    assigned_agent: Optional[str] = Field(default=None, description="Name of the assigned agent")

    inputs: list[str] = Field(default_factory=list, description="Input artifact paths/IDs")
    outputs: list[str] = Field(default_factory=list, description="Expected output artifact paths/IDs")
    artifacts: list[str] = Field(default_factory=list, description="Actually produced artifact paths")

    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    failure_reason: Optional[str] = Field(default=None)

    tags: list[str] = Field(default_factory=list, description="Tags for routing (e.g., ['code', 'python'])")
    context: dict = Field(default_factory=dict, description="Additional context for the agent")
    metrics: TicketMetrics = Field(default_factory=TicketMetrics)

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class TicketResult(BaseModel):
    """Result returned by an agent after executing a ticket."""

    artifacts: list[str] = Field(default_factory=list, description="Paths to produced artifacts")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    errors: list[str] = Field(default_factory=list)
    notes: Optional[str] = Field(default=None, description="Agent notes about execution")
    metrics: TicketMetrics = Field(default_factory=TicketMetrics)


class TicketPlan(BaseModel):
    """A planned ticket from the PlannerAgent (before IDs are assigned)."""

    objective: str
    dependencies: list[str] = Field(default_factory=list, description="References to other planned ticket objectives or IDs")
    outputs: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)


class DecompositionPlan(BaseModel):
    """Output of the PlannerAgent - a list of tickets to create."""

    tickets: list[TicketPlan] = Field(..., min_length=1, max_length=50)
    reasoning: Optional[str] = Field(default=None, description="Planner's reasoning for this decomposition")


# === Run Models ===


class RunConfig(BaseModel):
    """Configuration for a single run."""

    mode: RunMode = "atp"
    max_concurrency: int = 4
    max_iterations: int = 200
    max_repairs_per_ticket: int = 2
    max_total_repairs: int = 10
    confidence_threshold: float = 0.6
    tool_allowlist: list[str] = Field(default_factory=list)
    tool_timeout_s: int = 30


class RunSummary(BaseModel):
    """Summary of a completed run."""

    run_id: str
    mode: RunMode
    task_name: str
    final_status: str
    success: bool = False
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    root_artifacts: list[str] = Field(default_factory=list)
    error: Optional[str] = Field(default=None)


# === LLM Types ===


class LLMMessage(BaseModel):
    """A message in an LLM conversation."""

    role: Literal["system", "user", "assistant"] = "user"
    content: str


class LLMResponse(BaseModel):
    """Response from an LLM call."""

    content: str
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    provider: str = ""
    latency_ms: int = 0
    raw: Optional[dict] = Field(default=None, exclude=True)


# === Tool Types ===


class ToolCallResult(BaseModel):
    """Result of a tool call."""

    tool: str
    command: str
    success: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    error: Optional[str] = Field(default=None)

