"""Data Agent - Handles data processing and analysis tasks."""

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


class DataOutput(BaseModel):
    """Structured output from the data agent."""

    reasoning: str = Field(..., description="Explanation of the data processing approach")
    code: str = Field(..., description="Python code to execute for data processing")
    output_files: list[str] = Field(
        default_factory=list,
        description="List of output file paths that will be created",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence in the solution",
    )
    notes: str = Field(default="", description="Additional notes")


class DataAgent(Agent):
    """
    Agent that handles data processing and analysis tasks.

    Capabilities:
    - Clean and transform datasets
    - Compute statistics and aggregations
    - Detect anomalies
    - Generate reports and summaries
    - Export processed data
    """

    name = "data"
    description = "Handles data cleaning, analysis, aggregation, and transformation"
    tags = ["data", "csv", "dataframe", "analysis", "cleaning", "aggregation", "statistics", "pandas"]

    async def execute(
        self,
        ticket: Ticket,
        tool_runtime: "ToolRuntime",
    ) -> TicketResult:
        """Execute a data processing task."""
        self.reset_metrics()

        # Read input data files
        input_contents = {}
        for input_path in ticket.inputs:
            try:
                content = await tool_runtime.read_file(input_path)
                input_contents[input_path] = content
                self.record_tool_call()
            except FileNotFoundError:
                pass

        # List available files
        try:
            workspace_files = await tool_runtime.list_dir(".")
            self.record_tool_call()
        except Exception:
            workspace_files = []

        # Build the prompt
        system_prompt = self._build_system_prompt(ticket, workspace_files)
        user_prompt = self._build_user_prompt(ticket, input_contents)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        try:
            result = await self.call_llm_structured(
                messages,
                DataOutput,
                temperature=0.2,
            )

            # Write the Python script
            script_path = "data_processing.py"
            await tool_runtime.write_file(script_path, result.code)
            self.record_tool_call()

            # Execute the script
            cmd_result = await tool_runtime.run_shell(f"python {script_path}")
            self.record_tool_call()

            artifacts = [script_path]
            errors = []

            if cmd_result.success:
                # Check for output files
                for out_file in result.output_files:
                    if await tool_runtime.file_exists(out_file):
                        artifacts.append(out_file)
                    else:
                        errors.append(f"Expected output file not created: {out_file}")

                # Also check stdout for any created files
                if cmd_result.stdout:
                    artifacts.append("stdout.txt")
                    await tool_runtime.write_file("stdout.txt", cmd_result.stdout)

            else:
                errors.append(f"Script execution failed:\n{cmd_result.stderr}")

            return TicketResult(
                artifacts=artifacts,
                confidence=result.confidence if not errors else 0.5,
                errors=errors,
                notes=result.notes + (f"\n\nScript output:\n{cmd_result.stdout[:1000]}" if cmd_result.stdout else ""),
                metrics=self.get_metrics(),
            )

        except Exception as e:
            return TicketResult(
                artifacts=[],
                confidence=0.0,
                errors=[f"Data agent failed: {str(e)}"],
                metrics=self.get_metrics(),
            )

    def _build_system_prompt(
        self,
        ticket: Ticket,
        workspace_files: list[str],
    ) -> str:
        files_str = ", ".join(workspace_files[:20]) if workspace_files else "Empty"

        return f"""You are an expert data engineer/analyst working on a data processing task.

Your task objective: {ticket.objective}

Available files in workspace: {files_str}

Guidelines:
1. Write clean, efficient Python code using pandas when appropriate
2. Include proper error handling
3. Print progress messages to stdout
4. Save outputs to files as specified
5. Include data validation and sanity checks
6. Document your approach in comments

You must respond with a JSON object containing:
- "reasoning": Your approach to the data task
- "code": Complete Python script to execute (will be run as a standalone script)
- "output_files": List of output file paths that your script will create
- "confidence": Your confidence in the solution (0.0-1.0)
- "notes": Any additional notes

Important: Your Python code should be a complete, runnable script. Use standard library + pandas/numpy if needed.
The script will be saved and executed via `python script.py`."""

    def _build_user_prompt(
        self,
        ticket: Ticket,
        input_contents: dict[str, str],
    ) -> str:
        parts = [f"**Objective:** {ticket.objective}"]

        if ticket.outputs:
            parts.append(f"**Expected Outputs:** {', '.join(ticket.outputs)}")

        if input_contents:
            parts.append("\n**Input Data (first 2000 chars of each file):**")
            for path, content in input_contents.items():
                preview = content[:2000] + "..." if len(content) > 2000 else content
                parts.append(f"\n### {path}\n```\n{preview}\n```")

        if ticket.context:
            parts.append(f"\n**Additional Context:** {json.dumps(ticket.context)}")

        parts.append("\nPlease write the data processing script.")

        return "\n".join(parts)

