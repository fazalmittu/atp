"""Runners - Execute tasks in mono and ATP modes for evaluation."""

import asyncio
import shutil
import time
from pathlib import Path
from typing import Optional

from config import config
from core.engine import ATPEngine, generate_run_id
from core.types import RunConfig, RunSummary
from eval.scoring import Scorer, TaskScore
from eval.task_suite import EvalTask, TaskSuite
from llm.client import LLMClient


class TaskRunner:
    """Runs individual tasks for evaluation."""

    def __init__(
        self,
        llm: LLMClient,
        runs_dir: Optional[Path] = None,
    ):
        self.llm = llm
        self.runs_dir = runs_dir or config.runs_dir
        self.scorer = Scorer()

    def _create_run_config(self, task: EvalTask, mode: str) -> RunConfig:
        """Create a run config from a task definition."""
        return RunConfig(
            mode=mode,
            max_concurrency=config.max_concurrency,
            max_iterations=task.max_iterations,
            max_repairs_per_ticket=min(task.max_repairs, config.max_repairs_per_ticket),
            max_total_repairs=task.max_repairs,
            confidence_threshold=config.verifier_confidence_threshold,
            tool_allowlist=task.tool_policy.allowed_commands or config.tool_allowlist,
            tool_timeout_s=task.tool_policy.timeout_per_call_s,
        )

    async def run_task(
        self,
        task: EvalTask,
        mode: str,
        task_dir: Optional[Path] = None,
    ) -> tuple[RunSummary, TaskScore]:
        """
        Run a single task and return the summary and score.

        Args:
            task: The task to run
            mode: "atp" or "mono"
            task_dir: Directory containing task input files

        Returns:
            Tuple of (RunSummary, TaskScore)
        """
        run_config = self._create_run_config(task, mode)
        engine = ATPEngine(llm=self.llm, config=run_config, runs_dir=self.runs_dir)

        # Resolve input paths
        input_paths = []
        if task_dir:
            for input_path in task.input_paths:
                full_path = task_dir / input_path
                if full_path.exists():
                    input_paths.append(str(full_path))

        # Run the task
        summary = await engine.run(
            task=task.root_task,
            task_name=task.name,
            inputs=input_paths,
            mode=mode,
        )

        # Get workspace dir for scoring
        workspace_dir = self.runs_dir / summary.run_id / "workspace"

        # Score the result
        score = await self.scorer.score_task(task, summary, workspace_dir)

        return summary, score


class SuiteRunner:
    """Runs a full task suite for evaluation."""

    def __init__(
        self,
        llm: LLMClient,
        runs_dir: Optional[Path] = None,
        tasks_dir: Optional[Path] = None,
    ):
        self.llm = llm
        self.runs_dir = runs_dir or config.runs_dir
        self.tasks_dir = tasks_dir or config.tasks_dir
        self.task_runner = TaskRunner(llm, runs_dir)
        self.scorer = Scorer()

    async def run_suite(
        self,
        suite: TaskSuite,
        mode: str,
        categories: Optional[list[str]] = None,
        task_names: Optional[list[str]] = None,
        parallel: bool = False,
    ) -> list[tuple[EvalTask, RunSummary, TaskScore]]:
        """
        Run all tasks in a suite.

        Args:
            suite: The task suite to run
            mode: "atp" or "mono"
            categories: Optional filter by categories
            task_names: Optional filter by task names
            parallel: Run tasks in parallel (not recommended for benchmarking)

        Returns:
            List of (task, summary, score) tuples
        """
        # Filter tasks
        tasks = suite.list_tasks()

        if categories:
            tasks = [t for t in tasks if t.category in categories]

        if task_names:
            tasks = [t for t in tasks if t.name in task_names]

        if not tasks:
            return []

        results = []

        if parallel:
            # Run in parallel (for speed, not accuracy)
            async def run_one(task: EvalTask):
                task_dir = self._get_task_dir(task)
                summary, score = await self.task_runner.run_task(task, mode, task_dir)
                return (task, summary, score)

            results = await asyncio.gather(
                *(run_one(t) for t in tasks),
                return_exceptions=True,
            )

            # Filter out exceptions
            results = [r for r in results if isinstance(r, tuple)]

        else:
            # Run sequentially (recommended for accurate benchmarking)
            for task in tasks:
                try:
                    task_dir = self._get_task_dir(task)
                    summary, score = await self.task_runner.run_task(task, mode, task_dir)
                    results.append((task, summary, score))
                except Exception as e:
                    # Create a failed result
                    from core.types import RunMetrics

                    failed_summary = RunSummary(
                        run_id="failed",
                        mode=mode,
                        task_name=task.name,
                        final_status="error",
                        success=False,
                        metrics=RunMetrics(),
                        error=str(e),
                    )
                    failed_score = TaskScore(
                        task_name=task.name,
                        mode=mode,
                        success=False,
                        score=0.0,
                        errors=[str(e)],
                    )
                    results.append((task, failed_summary, failed_score))

        return results

    def _get_task_dir(self, task: EvalTask) -> Optional[Path]:
        """Get the directory containing task input files."""
        # Try common patterns
        candidates = [
            self.tasks_dir / task.category / task.name,
            self.tasks_dir / task.name,
            self.tasks_dir / task.category,
        ]

        for candidate in candidates:
            if candidate.exists() and candidate.is_dir():
                return candidate

        return self.tasks_dir


class ComparisonRunner:
    """Runs tasks in both mono and ATP modes for comparison."""

    def __init__(
        self,
        llm: LLMClient,
        runs_dir: Optional[Path] = None,
        tasks_dir: Optional[Path] = None,
    ):
        self.llm = llm
        self.runs_dir = runs_dir or config.runs_dir
        self.tasks_dir = tasks_dir or config.tasks_dir
        self.suite_runner = SuiteRunner(llm, runs_dir, tasks_dir)
        self.scorer = Scorer()

    async def run_comparison(
        self,
        suite: TaskSuite,
        categories: Optional[list[str]] = None,
        task_names: Optional[list[str]] = None,
    ) -> dict:
        """
        Run all tasks in both modes and compare results.

        Returns:
            Dict with mono_results, atp_results, and comparison metrics
        """
        # Run mono mode
        mono_results = await self.suite_runner.run_suite(
            suite, "mono", categories, task_names
        )

        # Run ATP mode
        atp_results = await self.suite_runner.run_suite(
            suite, "atp", categories, task_names
        )

        # Extract tasks and scores
        mono_scores = [score for _, _, score in mono_results]
        atp_scores = [score for _, _, score in atp_results]
        tasks = [task for task, _, _ in mono_results]

        # Aggregate
        mono_suite = self.scorer.aggregate_scores(
            suite.name, "mono", mono_scores, tasks
        )
        atp_suite = self.scorer.aggregate_scores(
            suite.name, "atp", atp_scores, tasks
        )

        # Calculate comparison metrics
        comparison = self._calculate_comparison(mono_suite, atp_suite, mono_scores, atp_scores)

        return {
            "suite_name": suite.name,
            "mono": mono_suite.to_dict(),
            "atp": atp_suite.to_dict(),
            "comparison": comparison,
        }

    def _calculate_comparison(
        self,
        mono_suite,
        atp_suite,
        mono_scores: list[TaskScore],
        atp_scores: list[TaskScore],
    ) -> dict:
        """Calculate comparison metrics between modes."""
        comparison = {}

        # Pass rate comparison
        comparison["pass_rate_diff"] = atp_suite.pass_rate - mono_suite.pass_rate
        comparison["atp_wins"] = sum(
            1 for m, a in zip(mono_scores, atp_scores) if a.score > m.score
        )
        comparison["mono_wins"] = sum(
            1 for m, a in zip(mono_scores, atp_scores) if m.score > a.score
        )
        comparison["ties"] = sum(
            1 for m, a in zip(mono_scores, atp_scores) if m.score == a.score
        )

        # Time comparison
        if mono_suite.total_wall_time_ms > 0:
            comparison["time_ratio"] = atp_suite.total_wall_time_ms / mono_suite.total_wall_time_ms
        else:
            comparison["time_ratio"] = 1.0

        # Token comparison
        if mono_suite.total_tokens > 0:
            comparison["token_ratio"] = atp_suite.total_tokens / mono_suite.total_tokens
        else:
            comparison["token_ratio"] = 1.0

        # Per-task comparison
        per_task = []
        for m, a in zip(mono_scores, atp_scores):
            per_task.append({
                "task": m.task_name,
                "mono_score": m.score,
                "atp_score": a.score,
                "mono_time_ms": m.wall_time_ms,
                "atp_time_ms": a.wall_time_ms,
                "winner": "atp" if a.score > m.score else ("mono" if m.score > a.score else "tie"),
            })
        comparison["per_task"] = per_task

        return comparison

