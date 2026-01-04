"""Scoring - Metrics and scoring for ATP evaluation."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from core.types import RunMetrics, RunSummary
from eval.task_suite import EvalTask, ScoringConfig


@dataclass
class TaskScore:
    """Score for a single task execution."""

    task_name: str
    mode: str  # atp or mono

    # Core metrics
    success: bool = False
    score: float = 0.0  # 0.0 to 1.0
    wall_time_ms: int = 0

    # Detailed scores
    rubric_scores: dict[str, float] = field(default_factory=dict)
    penalties: dict[str, float] = field(default_factory=dict)

    # Resource usage
    num_tickets: int = 0
    tickets_done: int = 0
    tickets_failed: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    repairs: int = 0

    # Derived metrics
    efficiency: float = 0.0  # success / (tokens_out / 1000)
    parallelism_factor: float = 1.0

    # Errors
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "task_name": self.task_name,
            "mode": self.mode,
            "success": self.success,
            "score": self.score,
            "wall_time_ms": self.wall_time_ms,
            "rubric_scores": self.rubric_scores,
            "penalties": self.penalties,
            "num_tickets": self.num_tickets,
            "tickets_done": self.tickets_done,
            "tickets_failed": self.tickets_failed,
            "tool_calls": self.tool_calls,
            "llm_calls": self.llm_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "repairs": self.repairs,
            "efficiency": self.efficiency,
            "parallelism_factor": self.parallelism_factor,
            "errors": self.errors,
        }


@dataclass
class SuiteScore:
    """Aggregated scores for a task suite."""

    suite_name: str
    mode: str

    # Aggregates
    total_tasks: int = 0
    tasks_passed: int = 0
    pass_rate: float = 0.0
    mean_score: float = 0.0

    total_wall_time_ms: int = 0
    total_tokens: int = 0
    total_llm_calls: int = 0

    # Per-category scores
    category_scores: dict[str, float] = field(default_factory=dict)
    category_pass_rates: dict[str, float] = field(default_factory=dict)

    # Individual task scores
    task_scores: list[TaskScore] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "suite_name": self.suite_name,
            "mode": self.mode,
            "total_tasks": self.total_tasks,
            "tasks_passed": self.tasks_passed,
            "pass_rate": self.pass_rate,
            "mean_score": self.mean_score,
            "total_wall_time_ms": self.total_wall_time_ms,
            "total_tokens": self.total_tokens,
            "total_llm_calls": self.total_llm_calls,
            "category_scores": self.category_scores,
            "category_pass_rates": self.category_pass_rates,
            "task_scores": [ts.to_dict() for ts in self.task_scores],
        }


class Scorer:
    """Scores task executions based on configured rules."""

    def __init__(self, workspace_dir: Optional[Path] = None):
        self.workspace_dir = workspace_dir

    async def score_task(
        self,
        task: EvalTask,
        summary: RunSummary,
        workspace_dir: Path,
    ) -> TaskScore:
        """Score a single task execution."""
        score = TaskScore(
            task_name=task.name,
            mode=summary.mode,
            success=summary.success,
            wall_time_ms=summary.metrics.wall_time_ms,
            num_tickets=summary.metrics.num_tickets,
            tickets_done=summary.metrics.tickets_done,
            tickets_failed=summary.metrics.tickets_failed,
            tool_calls=summary.metrics.total_tool_calls,
            llm_calls=summary.metrics.total_llm_calls,
            tokens_in=summary.metrics.total_tokens_in,
            tokens_out=summary.metrics.total_tokens_out,
            repairs=summary.metrics.total_repairs,
        )

        if summary.error:
            score.errors.append(summary.error)

        # Calculate score based on scoring config
        scoring_config = task.scoring

        if scoring_config.type == "binary":
            score.score = await self._score_binary(task, summary, workspace_dir)
        elif scoring_config.type == "rubric":
            score.score, score.rubric_scores = await self._score_rubric(
                task, summary, workspace_dir
            )
        else:
            # Default to binary
            score.score = 1.0 if summary.success else 0.0

        # Apply penalties
        score.penalties, penalty_total = self._calculate_penalties(task, summary)
        score.score = max(0.0, score.score - penalty_total)

        # Calculate efficiency
        if score.tokens_out > 0:
            score.efficiency = score.score / (score.tokens_out / 1000)

        # Update success based on score threshold
        score.success = score.score >= 0.5

        return score

    async def _score_binary(
        self,
        task: EvalTask,
        summary: RunSummary,
        workspace_dir: Path,
    ) -> float:
        """Binary scoring: 1.0 if all requirements met, 0.0 otherwise."""
        if not summary.success:
            return 0.0

        # Check required outputs
        for output in task.scoring.required_outputs:
            output_path = workspace_dir / output
            if not output_path.exists():
                # Also check in artifacts
                if output not in summary.root_artifacts:
                    return 0.0

        return 1.0

    async def _score_rubric(
        self,
        task: EvalTask,
        summary: RunSummary,
        workspace_dir: Path,
    ) -> tuple[float, dict[str, float]]:
        """Rubric-based scoring with weighted criteria."""
        rubric = task.scoring.rubric
        scores: dict[str, float] = {}
        total_weight = sum(rubric.values())

        if total_weight == 0:
            return 1.0 if summary.success else 0.0, {}

        for criterion, weight in rubric.items():
            criterion_score = await self._evaluate_criterion(
                criterion, task, summary, workspace_dir
            )
            scores[criterion] = criterion_score

        # Calculate weighted average
        weighted_sum = sum(scores[c] * rubric[c] for c in rubric)
        final_score = weighted_sum / total_weight

        return final_score, scores

    async def _evaluate_criterion(
        self,
        criterion: str,
        task: EvalTask,
        summary: RunSummary,
        workspace_dir: Path,
    ) -> float:
        """Evaluate a single rubric criterion."""
        criterion_lower = criterion.lower()

        # Common criteria evaluators
        if "exists" in criterion_lower or "created" in criterion_lower:
            # Check if expected outputs exist
            for output in task.expected_outputs[:3]:  # Check first 3
                if (workspace_dir / output).exists():
                    return 1.0
            return 0.0

        elif "runs" in criterion_lower or "executes" in criterion_lower:
            # Check if code runs without error
            if summary.success and summary.metrics.tool_calls > 0:
                return 1.0
            return 0.5 if summary.metrics.tool_calls > 0 else 0.0

        elif "test" in criterion_lower or "pass" in criterion_lower:
            # Check if tests pass
            if summary.success:
                return 1.0
            # Partial credit if some work was done
            if summary.metrics.tickets_done > 0:
                return 0.5
            return 0.0

        elif "structure" in criterion_lower or "format" in criterion_lower:
            # Check document structure
            for output in task.expected_outputs:
                output_path = workspace_dir / output
                if output_path.exists():
                    content = output_path.read_text()
                    # Check for headers/structure
                    if re.search(r"^#+\s+\w+", content, re.MULTILINE):
                        return 1.0
                    if re.search(r"^\d+\.\s+\w+", content, re.MULTILINE):
                        return 0.8
            return 0.3 if summary.root_artifacts else 0.0

        elif "complete" in criterion_lower:
            # Check completeness based on artifacts
            if len(summary.root_artifacts) >= len(task.expected_outputs):
                return 1.0
            if summary.root_artifacts:
                return len(summary.root_artifacts) / max(len(task.expected_outputs), 1)
            return 0.0

        elif "actionable" in criterion_lower:
            # Check for actionable content
            for output in task.expected_outputs:
                output_path = workspace_dir / output
                if output_path.exists():
                    content = output_path.read_text()
                    # Look for action words
                    if re.search(r"\b(todo|action|step|task|do|complete|finish)\b", content, re.I):
                        return 1.0
            return 0.5 if summary.success else 0.0

        elif "accurate" in criterion_lower or "correct" in criterion_lower:
            # Hard to evaluate automatically, use success as proxy
            return 1.0 if summary.success else 0.3

        else:
            # Unknown criterion, use success as proxy
            return 1.0 if summary.success else 0.0

    def _calculate_penalties(
        self,
        task: EvalTask,
        summary: RunSummary,
    ) -> tuple[dict[str, float], float]:
        """Calculate penalties for resource overuse, etc."""
        penalties: dict[str, float] = {}

        # Time penalty
        if summary.metrics.wall_time_ms > task.time_budget_s * 1000:
            overtime_factor = summary.metrics.wall_time_ms / (task.time_budget_s * 1000)
            penalties["overtime"] = min(0.2, (overtime_factor - 1) * 0.1)

        # Repair penalty
        if summary.metrics.total_repairs > task.max_repairs:
            penalties["excess_repairs"] = min(0.2, (summary.metrics.total_repairs - task.max_repairs) * 0.05)

        # Failure rate penalty
        if summary.metrics.num_tickets > 0:
            failure_rate = summary.metrics.tickets_failed / summary.metrics.num_tickets
            if failure_rate > 0.3:
                penalties["high_failure_rate"] = min(0.15, (failure_rate - 0.3) * 0.3)

        total_penalty = sum(penalties.values())
        return penalties, total_penalty

    def aggregate_scores(
        self,
        suite_name: str,
        mode: str,
        task_scores: list[TaskScore],
        tasks: list[EvalTask],
    ) -> SuiteScore:
        """Aggregate individual task scores into a suite score."""
        suite_score = SuiteScore(
            suite_name=suite_name,
            mode=mode,
            task_scores=task_scores,
            total_tasks=len(task_scores),
        )

        if not task_scores:
            return suite_score

        # Calculate aggregates
        suite_score.tasks_passed = sum(1 for ts in task_scores if ts.success)
        suite_score.pass_rate = suite_score.tasks_passed / len(task_scores)
        suite_score.mean_score = sum(ts.score for ts in task_scores) / len(task_scores)

        suite_score.total_wall_time_ms = sum(ts.wall_time_ms for ts in task_scores)
        suite_score.total_tokens = sum(ts.tokens_in + ts.tokens_out for ts in task_scores)
        suite_score.total_llm_calls = sum(ts.llm_calls for ts in task_scores)

        # Per-category analysis
        category_tasks: dict[str, list[TaskScore]] = {}
        for ts, task in zip(task_scores, tasks):
            cat = task.category
            if cat not in category_tasks:
                category_tasks[cat] = []
            category_tasks[cat].append(ts)

        for cat, scores in category_tasks.items():
            if scores:
                suite_score.category_scores[cat] = sum(s.score for s in scores) / len(scores)
                suite_score.category_pass_rates[cat] = sum(1 for s in scores if s.success) / len(scores)

        return suite_score

