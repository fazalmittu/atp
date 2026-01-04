"""ATP CLI - Command-line interface for running tasks."""

import asyncio
import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from config import config
from core.engine import ATPEngine
from core.types import RunConfig
from llm.client import create_llm_client

console = Console()


def load_task_file(task_path: str) -> dict:
    """Load a task from a JSON file."""
    path = Path(task_path)
    if not path.exists():
        raise click.ClickException(f"Task file not found: {task_path}")

    with open(path) as f:
        return json.load(f)


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """ATP - Agent Ticket Protocol

    A multi-agent task execution system with ticket-based coordination.
    """
    pass


@cli.command()
@click.option(
    "--task",
    "-t",
    required=True,
    help="Task file path (JSON) or inline task description",
)
@click.option(
    "--mode",
    "-m",
    type=click.Choice(["atp", "mono"]),
    default="atp",
    help="Execution mode: atp (multi-agent) or mono (single agent)",
)
@click.option(
    "--input",
    "-i",
    "inputs",
    multiple=True,
    help="Input file paths (can specify multiple)",
)
@click.option(
    "--max-concurrency",
    "-c",
    default=4,
    help="Maximum concurrent ticket execution",
)
@click.option(
    "--provider",
    "-p",
    type=click.Choice(["openai", "mock"]),
    default=None,
    help="LLM provider (defaults to config)",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Verbose output",
)
def run(task: str, mode: str, inputs: tuple, max_concurrency: int, provider: str, verbose: bool):
    """Run a task using ATP.

    Examples:

        # Run a task from a JSON file
        python -m atp.main run --task tasks/coding_01.json --mode atp

        # Run an inline task
        python -m atp.main run --task "Implement a fibonacci function in Python" --mode mono

        # Run with input files
        python -m atp.main run --task tasks/data_01.json -i data/input.csv
    """
    console.print(Panel.fit(
        f"[bold blue]ATP Runner[/bold blue]\n"
        f"Mode: [green]{mode}[/green] | Concurrency: {max_concurrency}",
        border_style="blue",
    ))

    # Determine if task is a file or inline
    if task.endswith(".json") and Path(task).exists():
        task_data = load_task_file(task)
        task_name = task_data.get("name", Path(task).stem)
        task_description = task_data.get("root_task", task_data.get("task", ""))
        task_inputs = list(inputs) + task_data.get("input_paths", [])
    else:
        task_name = "inline-task"
        task_description = task
        task_inputs = list(inputs)

    if not task_description:
        raise click.ClickException("No task description provided")

    console.print(f"\n[bold]Task:[/bold] {task_name}")
    console.print(f"[dim]{task_description[:200]}{'...' if len(task_description) > 200 else ''}[/dim]\n")

    # Setup LLM client
    llm_provider = provider or config.llm_provider
    if llm_provider == "openai" and not config.openai_api_key:
        console.print("[yellow]Warning: OPENAI_API_KEY not set. Using mock provider.[/yellow]")
        llm_provider = "mock"

    llm = create_llm_client(
        provider=llm_provider,
        api_key=config.openai_api_key,
        model=config.openai_model,
    )

    # Create run config
    run_config = RunConfig(
        mode=mode,
        max_concurrency=max_concurrency,
        max_iterations=config.max_iterations,
        max_repairs_per_ticket=config.max_repairs_per_ticket,
        max_total_repairs=config.max_total_repairs_per_run,
        confidence_threshold=config.verifier_confidence_threshold,
        tool_allowlist=config.tool_allowlist,
        tool_timeout_s=config.tool_timeout_s,
    )

    # Create engine and run
    engine = ATPEngine(llm=llm, config=run_config, runs_dir=config.runs_dir)

    with console.status("[bold green]Running task...") as status:
        summary = asyncio.run(engine.run(
            task=task_description,
            task_name=task_name,
            inputs=task_inputs,
            mode=mode,
        ))

    # Display results
    console.print("\n")

    if summary.success:
        console.print("[bold green]✓ Task completed successfully![/bold green]\n")
    else:
        console.print(f"[bold red]✗ Task failed[/bold red]\n")
        if summary.error:
            console.print(f"[red]Error: {summary.error}[/red]\n")

    # Metrics table
    table = Table(title="Run Metrics", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Run ID", summary.run_id)
    table.add_row("Mode", summary.mode)
    table.add_row("Wall Time", f"{summary.metrics.wall_time_ms / 1000:.2f}s")
    table.add_row("Tickets", str(summary.metrics.num_tickets))
    table.add_row("Tickets Done", str(summary.metrics.tickets_done))
    table.add_row("Tickets Failed", str(summary.metrics.tickets_failed))
    table.add_row("Tool Calls", str(summary.metrics.total_tool_calls))
    table.add_row("LLM Calls", str(summary.metrics.total_llm_calls))
    table.add_row("Tokens In", f"{summary.metrics.total_tokens_in:,}")
    table.add_row("Tokens Out", f"{summary.metrics.total_tokens_out:,}")
    table.add_row("Repairs", str(summary.metrics.total_repairs))

    console.print(table)

    # Artifacts
    if summary.root_artifacts:
        console.print("\n[bold]Artifacts:[/bold]")
        for artifact in summary.root_artifacts:
            console.print(f"  • {artifact}")

    console.print(f"\n[dim]Run directory: {config.runs_dir / summary.run_id}[/dim]")

    # Exit code
    sys.exit(0 if summary.success else 1)


@cli.command()
@click.argument("run_id")
def status(run_id: str):
    """Show status of a run."""
    from db.store import TicketStore

    run_dir = config.runs_dir / run_id
    if not run_dir.exists():
        raise click.ClickException(f"Run not found: {run_id}")

    store = TicketStore(run_dir / "run.db")

    # Get run info
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        console.print(f"[bold]Run:[/bold] {run_id}")
        console.print(f"[bold]Status:[/bold] {summary.get('final_status', 'unknown')}")
        console.print(f"[bold]Success:[/bold] {summary.get('success', False)}")
    else:
        console.print(f"[bold]Run:[/bold] {run_id}")
        console.print("[yellow]Run in progress or summary not available[/yellow]")

    # List tickets
    tickets = store.list_tickets(run_id)

    if tickets:
        table = Table(title="Tickets", show_header=True)
        table.add_column("ID", style="cyan")
        table.add_column("Status")
        table.add_column("Agent")
        table.add_column("Objective", max_width=50)

        for t in tickets:
            status_style = {
                "DONE": "green",
                "FAILED": "red",
                "IN_PROGRESS": "yellow",
                "OPEN": "white",
                "CANCELED": "dim",
            }.get(t.status.value, "white")

            table.add_row(
                t.ticket_id,
                f"[{status_style}]{t.status.value}[/{status_style}]",
                t.assigned_agent or "-",
                t.objective[:50] + "..." if len(t.objective) > 50 else t.objective,
            )

        console.print(table)


@cli.command()
@click.argument("run_id")
@click.option("--limit", "-n", default=50, help="Number of events to show")
def events(run_id: str, limit: int):
    """Show events for a run."""
    from db.store import TicketStore

    run_dir = config.runs_dir / run_id
    if not run_dir.exists():
        raise click.ClickException(f"Run not found: {run_id}")

    store = TicketStore(run_dir / "run.db")
    events = store.list_events(run_id, limit=limit)

    table = Table(title=f"Events (last {limit})", show_header=True)
    table.add_column("Time", style="dim")
    table.add_column("Type", style="cyan")
    table.add_column("Ticket")
    table.add_column("Details", max_width=60)

    for e in events:
        ts = e["ts"].split("T")[1][:8] if "T" in e["ts"] else e["ts"]
        details = json.dumps(e["payload"])[:60] if e["payload"] else ""

        table.add_row(
            ts,
            e["type"],
            e["ticket_id"] or "-",
            details,
        )

    console.print(table)


@cli.command()
@click.option("--limit", "-n", default=10, help="Number of runs to show")
def list_runs(limit: int):
    """List recent runs."""
    runs_dir = config.runs_dir

    if not runs_dir.exists():
        console.print("[yellow]No runs found.[/yellow]")
        return

    # Get all run directories sorted by modification time
    run_dirs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )[:limit]

    if not run_dirs:
        console.print("[yellow]No runs found.[/yellow]")
        return

    table = Table(title="Recent Runs", show_header=True)
    table.add_column("Run ID", style="cyan")
    table.add_column("Status")
    table.add_column("Mode")
    table.add_column("Task")
    table.add_column("Tickets")

    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                summary = json.load(f)

            status = summary.get("final_status", "unknown")
            status_style = "green" if summary.get("success") else "red"
            metrics = summary.get("metrics", {})

            table.add_row(
                run_dir.name,
                f"[{status_style}]{status}[/{status_style}]",
                summary.get("mode", "?"),
                summary.get("task_name", "?")[:30],
                str(metrics.get("num_tickets", "?")),
            )
        else:
            table.add_row(run_dir.name, "[yellow]in progress[/yellow]", "?", "?", "?")

    console.print(table)


if __name__ == "__main__":
    cli()

