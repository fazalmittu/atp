"""Benchmark CLI - Run evaluations and produce reports."""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import config
from eval.runners import ComparisonRunner, SuiteRunner, TaskRunner
from eval.scoring import Scorer, SuiteScore
from eval.task_suite import TaskSuite
from llm.client import create_llm_client

console = Console()


def get_llm_client(provider: Optional[str] = None):
    """Get the LLM client based on config."""
    llm_provider = provider or config.llm_provider

    if llm_provider == "openai" and not config.openai_api_key:
        console.print("[yellow]Warning: OPENAI_API_KEY not set. Using mock provider.[/yellow]")
        llm_provider = "mock"

    return create_llm_client(
        provider=llm_provider,
        api_key=config.openai_api_key,
        model=config.openai_model,
    )


@click.group()
def cli():
    """ATP Benchmark - Evaluate ATP vs Mono performance."""
    pass


@cli.command("run-task")
@click.argument("task_file")
@click.option("--mode", "-m", type=click.Choice(["atp", "mono"]), default="atp")
@click.option("--provider", "-p", type=click.Choice(["openai", "mock"]), default=None)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output file for results")
def run_task(task_file: str, mode: str, provider: Optional[str], output: Optional[str]):
    """Run a single task and show the score."""
    task_path = Path(task_file)

    if not task_path.exists():
        raise click.ClickException(f"Task file not found: {task_file}")

    # Load task
    with open(task_path) as f:
        from eval.task_suite import EvalTask
        task = EvalTask.model_validate(json.load(f))

    console.print(Panel.fit(
        f"[bold blue]Running Task[/bold blue]\n"
        f"Task: {task.name}\n"
        f"Mode: [green]{mode}[/green]",
        border_style="blue",
    ))

    llm = get_llm_client(provider)
    runner = TaskRunner(llm)

    with console.status("[bold green]Running task..."):
        summary, score = asyncio.run(runner.run_task(task, mode, task_path.parent))

    # Display results
    _display_score(score)

    if output:
        with open(output, "w") as f:
            json.dump({
                "task": task.model_dump(),
                "summary": summary.model_dump(),
                "score": score.to_dict(),
            }, f, indent=2)
        console.print(f"\n[dim]Results saved to {output}[/dim]")


@cli.command("run-suite")
@click.argument("suite_path")
@click.option("--mode", "-m", type=click.Choice(["atp", "mono", "both"]), default="both")
@click.option("--category", "-c", multiple=True, help="Filter by category")
@click.option("--task", "-t", multiple=True, help="Filter by task name")
@click.option("--provider", "-p", type=click.Choice(["openai", "mock"]), default=None)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output file for results")
@click.option("--parallel", is_flag=True, help="Run tasks in parallel")
def run_suite(
    suite_path: str,
    mode: str,
    category: tuple,
    task: tuple,
    provider: Optional[str],
    output: Optional[str],
    parallel: bool,
):
    """Run a task suite and show aggregate scores."""
    suite_dir = Path(suite_path)

    if not suite_dir.exists():
        raise click.ClickException(f"Suite directory not found: {suite_path}")

    # Load suite
    suite = TaskSuite.load_from_directory(suite_dir)

    if not suite.tasks:
        raise click.ClickException(f"No tasks found in {suite_path}")

    console.print(Panel.fit(
        f"[bold blue]Running Suite[/bold blue]\n"
        f"Suite: {suite.name} ({len(suite.tasks)} tasks)\n"
        f"Mode: [green]{mode}[/green]",
        border_style="blue",
    ))

    llm = get_llm_client(provider)
    categories = list(category) if category else None
    task_names = list(task) if task else None

    if mode == "both":
        runner = ComparisonRunner(llm, tasks_dir=suite_dir)

        with console.status("[bold green]Running comparison..."):
            results = asyncio.run(runner.run_comparison(suite, categories, task_names))

        _display_comparison(results)

        if output:
            with open(output, "w") as f:
                json.dump(results, f, indent=2)

    else:
        runner = SuiteRunner(llm, tasks_dir=suite_dir)

        with console.status(f"[bold green]Running {mode} mode..."):
            results = asyncio.run(runner.run_suite(suite, mode, categories, task_names, parallel))

        # Aggregate scores
        scorer = Scorer()
        tasks = [t for t, _, _ in results]
        scores = [s for _, _, s in results]
        suite_score = scorer.aggregate_scores(suite.name, mode, scores, tasks)

        _display_suite_score(suite_score)

        if output:
            with open(output, "w") as f:
                json.dump(suite_score.to_dict(), f, indent=2)

    if output:
        console.print(f"\n[dim]Results saved to {output}[/dim]")


@cli.command("compare")
@click.argument("suite_path")
@click.option("--output", "-o", type=click.Path(), default=None, help="Output file for results")
@click.option("--provider", "-p", type=click.Choice(["openai", "mock"]), default=None)
def compare(suite_path: str, output: Optional[str], provider: Optional[str]):
    """Run a comparison between ATP and Mono modes."""
    suite_dir = Path(suite_path)

    if not suite_dir.exists():
        raise click.ClickException(f"Suite directory not found: {suite_path}")

    suite = TaskSuite.load_from_directory(suite_dir)

    if not suite.tasks:
        raise click.ClickException(f"No tasks found in {suite_path}")

    console.print(Panel.fit(
        f"[bold blue]ATP vs Mono Comparison[/bold blue]\n"
        f"Suite: {suite.name} ({len(suite.tasks)} tasks)",
        border_style="blue",
    ))

    llm = get_llm_client(provider)
    runner = ComparisonRunner(llm, tasks_dir=suite_dir)

    with console.status("[bold green]Running comparison..."):
        results = asyncio.run(runner.run_comparison(suite))

    _display_comparison(results)

    if output:
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"\n[dim]Results saved to {output}[/dim]")


@cli.command("list-tasks")
@click.argument("suite_path")
def list_tasks(suite_path: str):
    """List all tasks in a suite."""
    suite_dir = Path(suite_path)

    if not suite_dir.exists():
        raise click.ClickException(f"Suite directory not found: {suite_path}")

    suite = TaskSuite.load_from_directory(suite_dir)

    table = Table(title=f"Tasks in {suite.name}", show_header=True)
    table.add_column("Name", style="cyan")
    table.add_column("Category")
    table.add_column("Difficulty")
    table.add_column("Description", max_width=50)

    for task in suite.list_tasks():
        table.add_row(
            task.name,
            task.category,
            task.difficulty,
            task.root_task[:50] + "..." if len(task.root_task) > 50 else task.root_task,
        )

    console.print(table)


def _display_score(score):
    """Display a single task score."""
    status = "[green]PASS[/green]" if score.success else "[red]FAIL[/red]"

    console.print(f"\n{status} Score: [bold]{score.score:.2f}[/bold]")

    if score.rubric_scores:
        console.print("\n[bold]Rubric Scores:[/bold]")
        for criterion, value in score.rubric_scores.items():
            console.print(f"  • {criterion}: {value:.2f}")

    if score.penalties:
        console.print("\n[bold]Penalties:[/bold]")
        for penalty, value in score.penalties.items():
            console.print(f"  • {penalty}: -{value:.2f}")

    if score.errors:
        console.print("\n[bold red]Errors:[/bold red]")
        for error in score.errors[:3]:
            console.print(f"  • {error[:100]}")


def _display_suite_score(suite_score: SuiteScore):
    """Display aggregate suite score."""
    console.print(f"\n[bold]Suite: {suite_score.suite_name}[/bold]")
    console.print(f"Mode: {suite_score.mode}")
    console.print(f"Pass Rate: [{'green' if suite_score.pass_rate >= 0.5 else 'red'}]{suite_score.pass_rate:.1%}[/]")
    console.print(f"Mean Score: {suite_score.mean_score:.2f}")
    console.print(f"Total Time: {suite_score.total_wall_time_ms / 1000:.1f}s")
    console.print(f"Total Tokens: {suite_score.total_tokens:,}")

    if suite_score.category_scores:
        console.print("\n[bold]Per-Category Scores:[/bold]")
        for cat, score in suite_score.category_scores.items():
            rate = suite_score.category_pass_rates.get(cat, 0)
            console.print(f"  • {cat}: {score:.2f} (pass rate: {rate:.1%})")


def _display_comparison(results: dict):
    """Display comparison results."""
    mono = results["mono"]
    atp = results["atp"]
    comp = results["comparison"]

    console.print("\n[bold]Summary[/bold]")

    table = Table(show_header=True)
    table.add_column("Metric")
    table.add_column("Mono", justify="right")
    table.add_column("ATP", justify="right")
    table.add_column("Δ", justify="right")

    table.add_row(
        "Pass Rate",
        f"{mono['pass_rate']:.1%}",
        f"{atp['pass_rate']:.1%}",
        f"{comp['pass_rate_diff']:+.1%}",
    )
    table.add_row(
        "Mean Score",
        f"{mono['mean_score']:.2f}",
        f"{atp['mean_score']:.2f}",
        f"{atp['mean_score'] - mono['mean_score']:+.2f}",
    )
    table.add_row(
        "Total Time",
        f"{mono['total_wall_time_ms'] / 1000:.1f}s",
        f"{atp['total_wall_time_ms'] / 1000:.1f}s",
        f"{comp['time_ratio']:.2f}x",
    )
    table.add_row(
        "Total Tokens",
        f"{mono['total_tokens']:,}",
        f"{atp['total_tokens']:,}",
        f"{comp['token_ratio']:.2f}x",
    )

    console.print(table)

    console.print(f"\n[bold]Head-to-Head:[/bold] ATP: {comp['atp_wins']} | Mono: {comp['mono_wins']} | Tie: {comp['ties']}")

    # Per-task results
    if comp.get("per_task"):
        console.print("\n[bold]Per-Task Results:[/bold]")
        task_table = Table(show_header=True)
        task_table.add_column("Task")
        task_table.add_column("Mono", justify="right")
        task_table.add_column("ATP", justify="right")
        task_table.add_column("Winner")

        for pt in comp["per_task"]:
            winner_style = "green" if pt["winner"] == "atp" else ("yellow" if pt["winner"] == "mono" else "dim")
            task_table.add_row(
                pt["task"][:30],
                f"{pt['mono_score']:.2f}",
                f"{pt['atp_score']:.2f}",
                f"[{winner_style}]{pt['winner']}[/{winner_style}]",
            )

        console.print(task_table)


if __name__ == "__main__":
    cli()

