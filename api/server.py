"""FastAPI server for ATP inspection and control."""

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import config
from db.store import TicketStore

app = FastAPI(
    title="ATP API",
    description="Agent Ticket Protocol - Inspection and Control API",
    version="0.1.0",
)

# CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# === Response Models ===


class RunResponse(BaseModel):
    run_id: str
    mode: str
    task_name: str
    final_status: Optional[str] = None
    success: Optional[bool] = None
    metrics: Optional[dict] = None
    error: Optional[str] = None


class TicketResponse(BaseModel):
    ticket_id: str
    run_id: str
    parent_id: Optional[str] = None
    objective: str
    status: str
    assigned_agent: Optional[str] = None
    dependencies: list[str] = []
    inputs: list[str] = []
    outputs: list[str] = []
    artifacts: list[str] = []
    confidence: float = 0.0
    failure_reason: Optional[str] = None
    tags: list[str] = []
    metrics: dict = {}


class EventResponse(BaseModel):
    event_id: str
    run_id: str
    ticket_id: Optional[str] = None
    ts: str
    type: str
    payload: dict = {}


class DAGNode(BaseModel):
    ticket_id: str
    objective: str
    status: str
    dependencies: list[str] = []
    children: list[str] = []


class DAGResponse(BaseModel):
    run_id: str
    nodes: list[DAGNode]


# === Helpers ===


def get_store(run_id: str) -> TicketStore:
    """Get a TicketStore for a run."""
    run_dir = config.runs_dir / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return TicketStore(run_dir / "run.db")


def load_summary(run_id: str) -> dict:
    """Load the summary.json for a run."""
    summary_path = config.runs_dir / run_id / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            return json.load(f)
    return {}


# === Endpoints ===


@app.get("/")
async def root():
    """API root - health check."""
    return {"status": "ok", "service": "ATP API", "version": "0.1.0"}


@app.get("/runs", response_model=list[RunResponse])
async def list_runs(
    limit: int = Query(default=20, le=100),
    offset: int = Query(default=0, ge=0),
):
    """List all runs."""
    runs_dir = config.runs_dir

    if not runs_dir.exists():
        return []

    run_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )[offset : offset + limit]

    runs = []
    for run_dir in run_dirs:
        summary = load_summary(run_dir.name)
        runs.append(RunResponse(
            run_id=run_dir.name,
            mode=summary.get("mode", "unknown"),
            task_name=summary.get("task_name", "unknown"),
            final_status=summary.get("final_status"),
            success=summary.get("success"),
            metrics=summary.get("metrics"),
            error=summary.get("error"),
        ))

    return runs


@app.get("/runs/{run_id}", response_model=RunResponse)
async def get_run(run_id: str):
    """Get details for a specific run."""
    run_dir = config.runs_dir / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    summary = load_summary(run_id)

    return RunResponse(
        run_id=run_id,
        mode=summary.get("mode", "unknown"),
        task_name=summary.get("task_name", "unknown"),
        final_status=summary.get("final_status"),
        success=summary.get("success"),
        metrics=summary.get("metrics"),
        error=summary.get("error"),
    )


@app.get("/runs/{run_id}/tickets", response_model=list[TicketResponse])
async def list_tickets(run_id: str):
    """List all tickets for a run."""
    store = get_store(run_id)
    tickets = store.list_tickets(run_id)

    return [
        TicketResponse(
            ticket_id=t.ticket_id,
            run_id=t.run_id,
            parent_id=t.parent_id,
            objective=t.objective,
            status=t.status.value,
            assigned_agent=t.assigned_agent,
            dependencies=t.dependencies,
            inputs=t.inputs,
            outputs=t.outputs,
            artifacts=t.artifacts,
            confidence=t.confidence,
            failure_reason=t.failure_reason,
            tags=t.tags,
            metrics=t.metrics.model_dump(),
        )
        for t in tickets
    ]


@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket(ticket_id: str, run_id: Optional[str] = None):
    """Get a specific ticket by ID."""
    # If run_id not provided, search in all runs
    if run_id:
        store = get_store(run_id)
        ticket = store.get_ticket(ticket_id)
        if not ticket:
            raise HTTPException(status_code=404, detail=f"Ticket not found: {ticket_id}")
    else:
        # Search all runs
        runs_dir = config.runs_dir
        ticket = None

        if runs_dir.exists():
            for run_dir in runs_dir.iterdir():
                if run_dir.is_dir():
                    try:
                        store = TicketStore(run_dir / "run.db")
                        ticket = store.get_ticket(ticket_id)
                        if ticket:
                            break
                    except Exception:
                        continue

        if not ticket:
            raise HTTPException(status_code=404, detail=f"Ticket not found: {ticket_id}")

    return TicketResponse(
        ticket_id=ticket.ticket_id,
        run_id=ticket.run_id,
        parent_id=ticket.parent_id,
        objective=ticket.objective,
        status=ticket.status.value,
        assigned_agent=ticket.assigned_agent,
        dependencies=ticket.dependencies,
        inputs=ticket.inputs,
        outputs=ticket.outputs,
        artifacts=ticket.artifacts,
        confidence=ticket.confidence,
        failure_reason=ticket.failure_reason,
        tags=ticket.tags,
        metrics=ticket.metrics.model_dump(),
    )


@app.get("/runs/{run_id}/dag", response_model=DAGResponse)
async def get_dag(run_id: str):
    """Get the ticket DAG for a run."""
    store = get_store(run_id)
    tickets = store.list_tickets(run_id)

    # Build parent-child relationships
    children_map: dict[str, list[str]] = {}
    for t in tickets:
        if t.parent_id:
            if t.parent_id not in children_map:
                children_map[t.parent_id] = []
            children_map[t.parent_id].append(t.ticket_id)

    nodes = [
        DAGNode(
            ticket_id=t.ticket_id,
            objective=t.objective[:100],
            status=t.status.value,
            dependencies=t.dependencies,
            children=children_map.get(t.ticket_id, []),
        )
        for t in tickets
    ]

    return DAGResponse(run_id=run_id, nodes=nodes)


@app.get("/runs/{run_id}/events", response_model=list[EventResponse])
async def list_events(
    run_id: str,
    limit: int = Query(default=100, le=1000),
    offset: int = Query(default=0, ge=0),
    ticket_id: Optional[str] = None,
):
    """List events for a run."""
    store = get_store(run_id)
    events = store.list_events(run_id, limit=limit, offset=offset, ticket_id=ticket_id)

    return [
        EventResponse(
            event_id=e["event_id"],
            run_id=e["run_id"],
            ticket_id=e["ticket_id"],
            ts=e["ts"],
            type=e["type"],
            payload=e["payload"],
        )
        for e in events
    ]


@app.get("/runs/{run_id}/artifacts")
async def list_artifacts(run_id: str):
    """List artifacts for a run."""
    run_dir = config.runs_dir / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    workspace_dir = run_dir / "workspace"
    artifacts_dir = run_dir / "artifacts"

    artifacts = []

    for dir_path in [workspace_dir, artifacts_dir]:
        if dir_path.exists():
            for file_path in dir_path.rglob("*"):
                if file_path.is_file():
                    artifacts.append({
                        "path": str(file_path.relative_to(run_dir)),
                        "size": file_path.stat().st_size,
                        "name": file_path.name,
                    })

    return {"run_id": run_id, "artifacts": artifacts}


@app.get("/runs/{run_id}/artifacts/{path:path}")
async def get_artifact(run_id: str, path: str):
    """Get content of a specific artifact."""
    run_dir = config.runs_dir / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    file_path = run_dir / path
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {path}")

    # Security: ensure path is within run_dir
    try:
        file_path.relative_to(run_dir)
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied")

    # Read and return content
    try:
        content = file_path.read_text()
        return {"path": path, "content": content}
    except UnicodeDecodeError:
        # Binary file
        return {"path": path, "content": None, "binary": True, "size": file_path.stat().st_size}


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """Run the API server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()

