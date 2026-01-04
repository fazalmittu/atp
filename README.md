# ATP - Agent Ticket Protocol

A multi-agent task execution system with ticket-based coordination and a benchmark harness for comparing ATP (multi-agent) vs mono-agent performance.

## Overview

ATP is a **control plane** for collaborative task completion. It:

1. Decomposes tasks into a **ticket DAG**
2. Routes tickets to specialized **worker agents**
3. Verifies outputs and repairs failures
4. Merges results into final artifacts

Agents coordinate via **tickets** stored in SQLite, making the system measurable, replayable, and benchmarkable.

## Quick Start

### Installation

```bash
# Clone the repository
cd atp

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env
# Edit .env with your OpenAI API key
```

### Run a Task

```bash
# Run a task in ATP mode (multi-agent)
python -m main run --task "Implement a fibonacci function in Python with tests" --mode atp

# Run in mono mode (single agent)
python -m main run --task "Implement a fibonacci function in Python with tests" --mode mono

# Run from a task file
python -m main run --task eval/tasks/coding/coding_01_fibonacci.json --mode atp
```

### Run Benchmarks

```bash
# Compare ATP vs mono on a task suite
python -m eval.benchmark compare eval/tasks/coding --output results.json

# Run a single task
python -m eval.benchmark run-task eval/tasks/coding/coding_01_fibonacci.json --mode atp

# List available tasks
python -m eval.benchmark list-tasks eval/tasks
```

### Start the API Server

```bash
python -m api.server
# API available at http://127.0.0.1:8000
```

## Project Structure

```
atp/
├── agents/                 # Agent implementations
│   ├── base.py            # Agent interface + registry
│   ├── planner_agent.py   # Decomposes tasks into tickets
│   ├── code_agent.py      # Coding tasks
│   ├── plan_agent.py      # Planning/documentation tasks
│   ├── data_agent.py      # Data processing tasks
│   ├── generalist_agent.py # General-purpose (mono mode)
│   └── repair_agent.py    # Failure repair strategies
├── core/
│   ├── types.py           # Pydantic models (Ticket, TicketResult, etc.)
│   ├── engine.py          # Main ATP execution loop
│   ├── router.py          # Ticket-to-agent routing
│   ├── verifier.py        # Result verification
│   ├── supervisor.py      # Run lifecycle management
│   └── tool_runtime.py    # Sandboxed tool execution
├── db/
│   ├── models.py          # SQLAlchemy models
│   ├── session.py         # Database session management
│   └── store.py           # TicketStore abstraction
├── llm/
│   └── client.py          # LLM adapter (OpenAI + Mock)
├── eval/
│   ├── task_suite.py      # Task definitions
│   ├── scoring.py         # Metrics and scoring
│   ├── runners.py         # Task execution runners
│   ├── benchmark.py       # Benchmark CLI
│   └── tasks/             # Starter task definitions
├── api/
│   └── server.py          # FastAPI inspection API
├── config.py              # Configuration (Pydantic settings)
├── main.py                # CLI entry point
└── requirements.txt
```

## Key Concepts

### Ticket

Atomic unit of work with:
- Objective and expected outputs
- Dependencies on other tickets
- Assigned agent
- Status (OPEN → IN_PROGRESS → DONE/FAILED)
- Metrics (time, tokens, tool calls)

### Ticket DAG

Tickets form a directed acyclic graph:
- Parent/child relationships = decomposition
- Dependencies = prerequisite constraints

### Execution Modes

- **ATP Mode**: PlannerAgent decomposes task → Router assigns tickets → Agents execute → Verifier validates → RepairAgent handles failures
- **Mono Mode**: Single GeneralistAgent handles entire task

## CLI Commands

```bash
# Run a task
python -m main run --task <task> --mode <atp|mono> [options]

# Check run status
python -m main status <run_id>

# View events
python -m main events <run_id>

# List recent runs
python -m main list-runs
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /runs` | List all runs |
| `GET /runs/{run_id}` | Get run details |
| `GET /runs/{run_id}/tickets` | List tickets for a run |
| `GET /runs/{run_id}/dag` | Get ticket DAG |
| `GET /runs/{run_id}/events` | Get event log |
| `GET /runs/{run_id}/artifacts` | List artifacts |

## Configuration

Set via environment variables or `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `ATP_LLM_PROVIDER` | openai | LLM provider (openai/mock) |
| `ATP_OPENAI_API_KEY` | - | OpenAI API key |
| `ATP_MAX_CONCURRENCY` | 4 | Max parallel ticket execution |
| `ATP_MAX_REPAIRS_PER_TICKET` | 2 | Repair attempts per ticket |
| `ATP_VERIFIER_CONFIDENCE_THRESHOLD` | 0.6 | Min confidence to pass |

## Starter Tasks

The eval suite includes 12 starter tasks:

**Coding (4)**
- `coding_01_fibonacci` - Implement fibonacci with tests
- `coding_02_bugfix` - Fix bugs in calculator module
- `coding_03_refactor` - Refactor messy code
- `coding_04_cli` - Build a CLI todo app

**Planning (3)**
- `planning_01_event` - Plan team-building event
- `planning_02_trip` - Plan business trip
- `planning_03_hiring` - Design hiring pipeline

**Data (3)**
- `data_01_clean` - Clean CSV data
- `data_02_metrics` - Compute website metrics
- `data_03_anomaly` - Detect sensor anomalies

**Tool (2)**
- `tool_01_filesystem` - Explore project directory
- `tool_02_pipeline` - Build log processing pipeline

## Development

```bash
# Run tests (when implemented)
pytest

# Start API in development
uvicorn api.server:app --reload

# Use mock LLM for testing
ATP_LLM_PROVIDER=mock python -m main run --task "test task"
```

## Architecture Notes

- **Tickets are the only shared memory** - agents don't communicate directly
- **Every state transition is logged** - full audit trail in `events` table
- **Verification is first-class** - all results are validated before marking done
- **Repair is automatic** - failures trigger RepairAgent for recovery

## License

MIT

