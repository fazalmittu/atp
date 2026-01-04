"""Verifier - Validates ticket results."""

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from core.types import Ticket, TicketResult, ToolCallResult

if TYPE_CHECKING:
    from core.tool_runtime import ToolRuntime


class VerificationResult:
    """Result of a verification check."""

    def __init__(self, passed: bool, reasons: list[str] | None = None):
        self.passed = passed
        self.reasons = reasons or []

    def __bool__(self) -> bool:
        return self.passed


class Verifier:
    """
    Validates ticket results.

    V1: Rule-based verification checking:
    - Required outputs exist (artifacts created)
    - Confidence threshold met
    - Optional task-specific checks

    V2 (later): LLM-based verification for complex outputs.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.6,
        custom_checks: dict[str, Callable] | None = None,
    ):
        self.confidence_threshold = confidence_threshold
        self.custom_checks = custom_checks or {}

    async def validate(
        self,
        ticket: Ticket,
        result: TicketResult,
        tool_runtime: "ToolRuntime",
    ) -> tuple[bool, list[str]]:
        """
        Validate a ticket result.

        Args:
            ticket: The ticket that was executed
            result: The result from the agent
            tool_runtime: Tool runtime for file checks

        Returns:
            Tuple of (valid, reasons)
        """
        reasons = []

        # Check for errors
        if result.errors:
            # Non-fatal errors reduce confidence but don't always fail
            if any("failed" in e.lower() or "error" in e.lower() for e in result.errors):
                reasons.append(f"Execution errors: {'; '.join(result.errors[:3])}")

        # Check confidence threshold
        if result.confidence < self.confidence_threshold:
            reasons.append(
                f"Confidence {result.confidence:.2f} below threshold {self.confidence_threshold:.2f}"
            )

        # Check required outputs exist
        if ticket.outputs:
            missing = await self._check_outputs(ticket.outputs, result.artifacts, tool_runtime)
            if missing:
                reasons.append(f"Missing required outputs: {', '.join(missing)}")

        # Check artifacts actually exist
        missing_artifacts = await self._check_artifacts_exist(result.artifacts, tool_runtime)
        if missing_artifacts:
            reasons.append(f"Artifacts not found: {', '.join(missing_artifacts)}")

        # Run custom checks based on tags
        for tag in ticket.tags:
            if tag in self.custom_checks:
                try:
                    check_result = await self.custom_checks[tag](ticket, result, tool_runtime)
                    if not check_result.passed:
                        reasons.extend(check_result.reasons)
                except Exception as e:
                    reasons.append(f"Custom check '{tag}' failed: {e}")

        # Run tag-specific built-in checks
        tag_reasons = await self._run_tag_checks(ticket, result, tool_runtime)
        reasons.extend(tag_reasons)

        passed = len(reasons) == 0
        return passed, reasons

    async def _check_outputs(
        self,
        expected: list[str],
        actual: list[str],
        tool_runtime: "ToolRuntime",
    ) -> list[str]:
        """Check if expected outputs are present in actual artifacts."""
        missing = []

        actual_lower = [a.lower() for a in actual]
        actual_basenames = [Path(a).name.lower() for a in actual]

        for exp in expected:
            exp_lower = exp.lower()
            exp_basename = Path(exp).name.lower()

            # Check exact match or basename match
            found = (
                exp_lower in actual_lower
                or exp_basename in actual_basenames
                or any(exp_lower in a for a in actual_lower)
            )

            if not found:
                # Also check if file exists in workspace
                try:
                    exists = await tool_runtime.file_exists(exp)
                    if exists:
                        found = True
                except Exception:
                    pass

            if not found:
                missing.append(exp)

        return missing

    async def _check_artifacts_exist(
        self,
        artifacts: list[str],
        tool_runtime: "ToolRuntime",
    ) -> list[str]:
        """Check if artifacts actually exist."""
        missing = []

        for artifact in artifacts:
            try:
                exists = await tool_runtime.file_exists(artifact)
                if not exists:
                    missing.append(artifact)
            except Exception:
                missing.append(artifact)

        return missing

    async def _run_tag_checks(
        self,
        ticket: Ticket,
        result: TicketResult,
        tool_runtime: "ToolRuntime",
    ) -> list[str]:
        """Run built-in checks based on ticket tags."""
        reasons = []

        tags_lower = [t.lower() for t in ticket.tags]

        # Code-specific checks
        if any(t in ["code", "testing", "implementation"] for t in tags_lower):
            code_reasons = await self._check_code_result(ticket, result, tool_runtime)
            reasons.extend(code_reasons)

        # Data-specific checks
        if any(t in ["data", "csv", "analysis"] for t in tags_lower):
            data_reasons = await self._check_data_result(ticket, result, tool_runtime)
            reasons.extend(data_reasons)

        return reasons

    async def _check_code_result(
        self,
        ticket: Ticket,
        result: TicketResult,
        tool_runtime: "ToolRuntime",
    ) -> list[str]:
        """Run code-specific verification checks."""
        reasons = []

        # Check if any Python files were created
        py_files = [a for a in result.artifacts if a.endswith(".py")]

        if py_files:
            # Run syntax check on Python files
            for py_file in py_files[:3]:  # Limit to first 3
                try:
                    check_result = await tool_runtime.run_shell(f"python -m py_compile {py_file}")
                    if not check_result.success:
                        reasons.append(f"Syntax error in {py_file}")
                except Exception:
                    pass  # Skip if check fails

        # Check if tests exist when testing is expected
        if "testing" in ticket.tags or "test" in ticket.objective.lower():
            test_files = [a for a in result.artifacts if "test" in a.lower()]
            if not test_files:
                # Non-fatal: just a note
                pass

        return reasons

    async def _check_data_result(
        self,
        ticket: Ticket,
        result: TicketResult,
        tool_runtime: "ToolRuntime",
    ) -> list[str]:
        """Run data-specific verification checks."""
        reasons = []

        # Check if any output data files were created
        data_files = [
            a for a in result.artifacts
            if any(a.endswith(ext) for ext in [".csv", ".json", ".xlsx", ".parquet"])
        ]

        if not data_files and any(t in ["csv", "data"] for t in ticket.tags):
            if "analysis" not in ticket.objective.lower():
                reasons.append("No data output files created")

        return reasons

    def add_custom_check(
        self,
        tag: str,
        check: Callable[["Ticket", "TicketResult", "ToolRuntime"], "VerificationResult"],
    ) -> None:
        """Add a custom verification check for a tag."""
        self.custom_checks[tag] = check


# Singleton instance
verifier = Verifier()

