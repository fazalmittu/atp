"""Code Agent - Handles coding tasks (implementation, testing, refactoring)."""

import json
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from agents.base import Agent
from core.types import (
    LLMMessage,
    Ticket,
    TicketResult,
)

if TYPE_CHECKING:
    from core.tool_runtime import ToolRuntime


class CodeOutput(BaseModel):
    """Structured output from the code agent."""

    reasoning: str = Field(..., description="Explanation of the approach")
    files: list[dict] = Field(
        ...,
        description="List of files to create/modify. Each has 'path' and 'content'",
    )
    commands: list[str] = Field(
        default_factory=list,
        description="Shell commands to run after creating files",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence in the solution",
    )
    notes: str = Field(default="", description="Additional notes about the implementation")


class CodeAgent(Agent):
    """
    Agent that handles coding tasks.

    Capabilities:
    - Implement functions, classes, modules
    - Write tests
    - Fix bugs
    - Refactor code
    """

    name = "code"
    description = "Handles coding tasks including implementation, testing, and refactoring"
    tags = ["code", "python", "javascript", "implementation", "testing", "refactoring", "bug", "api"]

    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """Execute a coding task."""
        self.reset_metrics()

        # Read any input files
        input_contents = {}
        for input_path in ticket.inputs:
            try:
                content = await tool_runtime.read_file(input_path)
                input_contents[input_path] = content
                self.record_tool_call()
            except FileNotFoundError:
                pass  # Input might be optional

        # List workspace to understand context
        try:
            workspace_files = await tool_runtime.list_dir(".")
            self.record_tool_call()
        except Exception:
            workspace_files = []

        # Build the prompt
        system_prompt = self._build_system_prompt(ticket, input_contents, workspace_files)
        user_prompt = self._build_user_prompt(ticket, input_contents)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        try:
            result = await self.call_llm_structured(
                messages,
                CodeOutput,
                temperature=0.2,  # Lower temp for code
            )

            # Write the files
            artifacts = []
            errors = []

            for file_info in result.files:
                path = file_info.get("path", "")
                content = file_info.get("content", "")

                if not path:
                    continue

                try:
                    await tool_runtime.write_file(path, content)
                    artifacts.append(path)
                    self.record_tool_call()
                except Exception as e:
                    errors.append(f"Failed to write {path}: {e}")

            # Run any commands
            for cmd in result.commands:
                try:
                    cmd_result = await tool_runtime.run_shell(cmd)
                    self.record_tool_call()
                    if not cmd_result.success:
                        errors.append(f"Command failed: {cmd}\n{cmd_result.stderr}")
                except Exception as e:
                    errors.append(f"Command error: {cmd}: {e}")

            return TicketResult(
                artifacts=artifacts,
                confidence=result.confidence if not errors else result.confidence * 0.7,
                errors=errors,
                notes=result.notes,
                metrics=self.get_metrics(),
            )

        except Exception as e:
            return TicketResult(
                artifacts=[],
                confidence=0.0,
                errors=[f"Code agent failed: {str(e)}"],
                metrics=self.get_metrics(),
            )

    def _build_system_prompt(
        self,
        ticket: Ticket,
        input_contents: dict[str, str],
        workspace_files: list[str],
    ) -> str:
        workspace_str = ", ".join(workspace_files[:20]) if workspace_files else "Empty"

        return f"""You are an expert software engineer working on a coding task.

Your task objective: {ticket.objective}

Workspace contents: {workspace_str}

Guidelines:
1. Write clean, well-documented code
2. Follow best practices for the language
3. Include error handling where appropriate
4. If writing tests, make them comprehensive
5. Use descriptive variable and function names
6. Keep files focused and modular

You must respond with a JSON object containing:
- "reasoning": Your approach to solving the problem
- "files": Array of objects with "path" and "content" for each file to create/modify
- "commands": Array of shell commands to run (e.g., for testing)
- "confidence": Your confidence in the solution (0.0-1.0)
- "notes": Any additional notes about the implementation"""

    def _build_user_prompt(
        self,
        ticket: Ticket,
        input_contents: dict[str, str],
    ) -> str:
        parts = [f"**Objective:** {ticket.objective}"]

        if ticket.outputs:
            parts.append(f"**Expected Outputs:** {', '.join(ticket.outputs)}")

        if input_contents:
            parts.append("\n**Input Files:**")
            for path, content in input_contents.items():
                # Truncate very long files
                truncated = content[:5000] + "..." if len(content) > 5000 else content
                parts.append(f"\n### {path}\n```\n{truncated}\n```")

        if ticket.context:
            parts.append(f"\n**Additional Context:** {json.dumps(ticket.context)}")

        parts.append("\nPlease implement the solution.")

        return "\n".join(parts)

