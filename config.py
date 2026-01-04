"""ATP Configuration - Pydantic Settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ATPConfig(BaseSettings):
    """Main configuration for ATP runtime."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Paths
    runs_dir: Path = Field(default=Path("runs"), description="Directory for run outputs")
    tasks_dir: Path = Field(default=Path("eval/tasks"), description="Directory for task definitions")

    # LLM (no prefix - uses OPENAI_API_KEY, OPENAI_MODEL directly)
    llm_provider: Literal["openai", "mock"] = Field(default="openai", alias="LLM_PROVIDER")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")
    openai_temperature: float = Field(default=0.7, ge=0.0, le=2.0, alias="OPENAI_TEMPERATURE")

    # Concurrency
    max_concurrency: int = Field(default=4, ge=1, le=20, alias="ATP_MAX_CONCURRENCY")

    # Planner
    planner_max_tickets: int = Field(default=20, ge=1, le=100, alias="ATP_PLANNER_MAX_TICKETS")

    # Repair limits
    max_repairs_per_ticket: int = Field(default=2, ge=0, le=10, alias="ATP_MAX_REPAIRS_PER_TICKET")
    max_total_repairs_per_run: int = Field(default=10, ge=0, le=50, alias="ATP_MAX_TOTAL_REPAIRS")
    max_iterations: int = Field(default=200, ge=1, le=1000, alias="ATP_MAX_ITERATIONS")

    # Verifier
    verifier_confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0, alias="ATP_CONFIDENCE_THRESHOLD")

    # Tool runtime
    tool_allowlist: list[str] = Field(
        default=[
            "python",
            "python3",
            "pytest",
            "ls",
            "cat",
            "grep",
            "find",
            "mkdir",
            "cp",
            "mv",
            "head",
            "tail",
            "wc",
            "sort",
            "uniq",
            "echo",
            "touch",
        ]
    )
    tool_timeout_s: int = Field(default=30, ge=1, le=300, alias="ATP_TOOL_TIMEOUT")
    tool_max_output_bytes: int = Field(default=100_000, ge=1000)

    # API
    api_host: str = Field(default="127.0.0.1", alias="ATP_API_HOST")
    api_port: int = Field(default=8000, alias="ATP_API_PORT")

    def get_run_dir(self, run_id: str) -> Path:
        """Get the directory for a specific run."""
        return self.runs_dir / run_id

    def get_workspace_dir(self, run_id: str) -> Path:
        """Get the workspace directory for a specific run."""
        return self.get_run_dir(run_id) / "workspace"

    def get_artifacts_dir(self, run_id: str) -> Path:
        """Get the artifacts directory for a specific run."""
        return self.get_run_dir(run_id) / "artifacts"

    def get_db_path(self, run_id: str) -> Path:
        """Get the SQLite database path for a specific run."""
        return self.get_run_dir(run_id) / "run.db"


# Global config instance
config = ATPConfig()

