"""Task Suite - Task definitions and loading for ATP evaluation."""

import json
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field


class ScoringConfig(BaseModel):
    """Configuration for scoring a task."""

    type: str = Field(default="binary", description="Scoring type: binary, rubric, custom")
    rubric: dict[str, float] = Field(default_factory=dict, description="Rubric items and weights")
    custom_scorer: Optional[str] = Field(default=None, description="Name of custom scorer function")
    required_outputs: list[str] = Field(default_factory=list, description="Required output files")
    required_patterns: list[str] = Field(default_factory=list, description="Patterns that must appear in outputs")


class ToolPolicy(BaseModel):
    """Policy for tool access during task execution."""

    allow_shell: bool = True
    allow_network: bool = False
    allowed_commands: list[str] = Field(default_factory=list)
    blocked_commands: list[str] = Field(default_factory=list)
    max_tool_calls: int = 100
    timeout_per_call_s: int = 30


class EvalTask(BaseModel):
    """Definition of a task for evaluation."""

    name: str = Field(..., description="Unique task name")
    category: str = Field(default="general", description="Task category (coding, planning, data, tool)")
    root_task: str = Field(..., description="The main task description")

    input_paths: list[str] = Field(default_factory=list, description="Input files to copy to workspace")
    expected_outputs: list[str] = Field(default_factory=list, description="Expected output artifacts")

    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)

    time_budget_s: int = Field(default=300, description="Time budget in seconds")
    max_iterations: int = Field(default=100, description="Max engine iterations")
    max_repairs: int = Field(default=5, description="Max repair attempts")

    difficulty: str = Field(default="medium", description="easy, medium, hard")
    tags: list[str] = Field(default_factory=list)

    setup_script: Optional[str] = Field(default=None, description="Script to run before task execution")
    validation_script: Optional[str] = Field(default=None, description="Script to validate outputs")

    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskSuite:
    """Collection of evaluation tasks."""

    def __init__(self, name: str = "default"):
        self.name = name
        self.tasks: dict[str, EvalTask] = {}
        self._custom_scorers: dict[str, Callable] = {}

    def add_task(self, task: EvalTask) -> None:
        """Add a task to the suite."""
        self.tasks[task.name] = task

    def get_task(self, name: str) -> Optional[EvalTask]:
        """Get a task by name."""
        return self.tasks.get(name)

    def list_tasks(self, category: Optional[str] = None) -> list[EvalTask]:
        """List all tasks, optionally filtered by category."""
        tasks = list(self.tasks.values())
        if category:
            tasks = [t for t in tasks if t.category == category]
        return tasks

    def list_categories(self) -> list[str]:
        """List all unique categories."""
        return list(set(t.category for t in self.tasks.values()))

    def register_scorer(self, name: str, scorer: Callable) -> None:
        """Register a custom scorer function."""
        self._custom_scorers[name] = scorer

    def get_scorer(self, name: str) -> Optional[Callable]:
        """Get a custom scorer by name."""
        return self._custom_scorers.get(name)

    @classmethod
    def load_from_directory(cls, directory: Path, suite_name: str = "default") -> "TaskSuite":
        """Load a task suite from a directory of JSON files."""
        suite = cls(name=suite_name)
        directory = Path(directory)

        if not directory.exists():
            return suite

        # Load all JSON files
        for json_file in directory.glob("**/*.json"):
            try:
                with open(json_file) as f:
                    data = json.load(f)

                # Handle both single task and list of tasks
                if isinstance(data, list):
                    for task_data in data:
                        task = EvalTask.model_validate(task_data)
                        suite.add_task(task)
                else:
                    task = EvalTask.model_validate(data)
                    suite.add_task(task)

            except Exception as e:
                print(f"Warning: Failed to load task from {json_file}: {e}")

        return suite

    def to_json(self) -> str:
        """Export the suite as JSON."""
        return json.dumps(
            {"name": self.name, "tasks": [t.model_dump() for t in self.tasks.values()]},
            indent=2,
        )

    @classmethod
    def from_json(cls, data: str | dict) -> "TaskSuite":
        """Load a suite from JSON."""
        if isinstance(data, str):
            data = json.loads(data)

        suite = cls(name=data.get("name", "default"))
        for task_data in data.get("tasks", []):
            suite.add_task(EvalTask.model_validate(task_data))

        return suite


# === Built-in Task Templates ===


def create_coding_task(
    name: str,
    description: str,
    difficulty: str = "medium",
    expected_outputs: list[str] | None = None,
    input_files: list[str] | None = None,
) -> EvalTask:
    """Create a coding task with sensible defaults."""
    return EvalTask(
        name=name,
        category="coding",
        root_task=description,
        input_paths=input_files or [],
        expected_outputs=expected_outputs or ["implementation.py"],
        scoring=ScoringConfig(
            type="rubric",
            rubric={
                "code_exists": 0.3,
                "code_runs": 0.3,
                "tests_pass": 0.4,
            },
            required_outputs=expected_outputs or [],
        ),
        difficulty=difficulty,
        tags=["code", "implementation"],
    )


def create_planning_task(
    name: str,
    description: str,
    difficulty: str = "medium",
    expected_outputs: list[str] | None = None,
) -> EvalTask:
    """Create a planning task with sensible defaults."""
    return EvalTask(
        name=name,
        category="planning",
        root_task=description,
        expected_outputs=expected_outputs or ["plan.md"],
        scoring=ScoringConfig(
            type="rubric",
            rubric={
                "document_exists": 0.2,
                "has_structure": 0.3,
                "is_complete": 0.3,
                "is_actionable": 0.2,
            },
        ),
        difficulty=difficulty,
        tags=["planning", "documentation"],
    )


def create_data_task(
    name: str,
    description: str,
    input_files: list[str],
    difficulty: str = "medium",
    expected_outputs: list[str] | None = None,
) -> EvalTask:
    """Create a data processing task with sensible defaults."""
    return EvalTask(
        name=name,
        category="data",
        root_task=description,
        input_paths=input_files,
        expected_outputs=expected_outputs or ["output.csv", "summary.txt"],
        scoring=ScoringConfig(
            type="rubric",
            rubric={
                "output_exists": 0.3,
                "correct_format": 0.3,
                "accurate_results": 0.4,
            },
        ),
        difficulty=difficulty,
        tags=["data", "processing"],
    )


def create_tool_task(
    name: str,
    description: str,
    difficulty: str = "medium",
    expected_outputs: list[str] | None = None,
) -> EvalTask:
    """Create a tool-heavy task with sensible defaults."""
    return EvalTask(
        name=name,
        category="tool",
        root_task=description,
        expected_outputs=expected_outputs or ["result.txt"],
        scoring=ScoringConfig(
            type="binary",
            required_outputs=expected_outputs or ["result.txt"],
        ),
        tool_policy=ToolPolicy(
            allow_shell=True,
            max_tool_calls=50,
        ),
        difficulty=difficulty,
        tags=["tool", "shell", "filesystem"],
    )

