"""Generalist Agent - Handles any task type, used for mono mode and fallback."""

import json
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


class GeneralistOutput(BaseModel):
    """Structured output from the generalist agent."""

    reasoning: str = Field(..., description="Explanation of the approach")
    files: list[dict] = Field(
        default_factory=list,
        description="List of files to create. Each has 'path' and 'content'",
    )
    commands: list[str] = Field(
        default_factory=list,
        description="Shell commands to run",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence in the solution",
    )
    notes: str = Field(default="", description="Additional notes")


class GeneralistAgent(Agent):
    """
    General-purpose agent that can handle any task type.

    Used for:
    - Mono mode (entire task handled by single agent)
    - Fallback when no specialized agent matches
    - Tasks that span multiple domains
    """

    name = "generalist"
    description = "General-purpose agent that handles any task type"
    tags = ["general", "any", "fallback"]

    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """Execute any task."""
        self.reset_metrics()

        # Gather context
        input_contents = {}
        for input_path in ticket.inputs:
            try:
                content = await tool_runtime.read_file(input_path)
                input_contents[input_path] = content
                self.record_tool_call()
            except FileNotFoundError:
                pass

        try:
            workspace_files = await tool_runtime.list_dir(".")
            self.record_tool_call()
        except Exception:
            workspace_files = []

        # Build prompts
        system_prompt = self._build_system_prompt(ticket, workspace_files)
        user_prompt = self._build_user_prompt(ticket, input_contents)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        try:
            result = await self.call_llm_structured(
                messages,
                GeneralistOutput,
                temperature=0.3,
            )

            artifacts = []
            errors = []

            # Write files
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

            # Run commands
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
                errors=[f"Generalist agent failed: {str(e)}"],
                metrics=self.get_metrics(),
            )

    def _build_system_prompt(
        self,
        ticket: Ticket,
        workspace_files: list[str],
    ) -> str:
        files_str = ", ".join(workspace_files[:20]) if workspace_files else "Empty"

        return f"""You are a highly capable AI assistant working on a task.

Your task objective: {ticket.objective}

Workspace contents: {files_str}

You can:
1. Create and modify files
2. Run shell commands (python, ls, cat, grep, etc.)
3. Analyze and process data
4. Write code, documentation, and plans

Guidelines:
1. Be thorough and complete
2. Create all necessary files for the task
3. Include proper documentation
4. Test your work when applicable

You must respond with a JSON object containing:
- "reasoning": Your approach to solving the task
- "files": Array of objects with "path" and "content" for files to create
- "commands": Array of shell commands to run (optional)
- "confidence": Your confidence in the solution (0.0-1.0)
- "notes": Any additional notes"""

    def _build_user_prompt(
        self,
        ticket: Ticket,
        input_contents: dict[str, str],
    ) -> str:
        parts = [f"**Task:** {ticket.objective}"]

        if ticket.outputs:
            parts.append(f"**Expected Outputs:** {', '.join(ticket.outputs)}")

        if ticket.tags:
            parts.append(f"**Tags:** {', '.join(ticket.tags)}")

        if input_contents:
            parts.append("\n**Available Input Files:**")
            for path, content in input_contents.items():
                truncated = content[:4000] + "..." if len(content) > 4000 else content
                parts.append(f"\n### {path}\n```\n{truncated}\n```")

        if ticket.context:
            parts.append(f"\n**Context:** {json.dumps(ticket.context)}")

        parts.append("\nPlease complete this task thoroughly.")

        return "\n".join(parts)

