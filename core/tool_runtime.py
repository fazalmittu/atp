"""Tool Runtime - Sandboxed tool execution for agents."""

import asyncio
import os
import shlex
from pathlib import Path
from typing import Callable

from core.types import ToolCallResult


class ToolRuntime:
    """
    Sandboxed tool runtime for agent tool calls.

    Provides file operations and shell commands within a restricted workspace.
    """

    def __init__(
        self,
        workspace_dir: Path,
        allowlist: list[str] | None = None,
        timeout_s: int = 30,
        max_output_bytes: int = 100_000,
        on_tool_call: Callable[[ToolCallResult], None] | None = None,
    ):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.allowlist = set(allowlist or [
            "python", "python3", "pytest", "ls", "cat", "grep", "find",
            "mkdir", "cp", "mv", "head", "tail", "wc", "sort", "uniq", "echo", "touch",
        ])
        self.timeout_s = timeout_s
        self.max_output_bytes = max_output_bytes
        self.on_tool_call = on_tool_call

    def _resolve_path(self, path: str) -> Path:
        """Resolve a path relative to workspace, ensuring it stays within."""
        if os.path.isabs(path):
            resolved = Path(path).resolve()
        else:
            resolved = (self.workspace_dir / path).resolve()

        # Security: ensure path is within workspace
        try:
            resolved.relative_to(self.workspace_dir)
        except ValueError:
            raise PermissionError(f"Path {path} is outside workspace")

        return resolved

    def _is_command_allowed(self, cmd: str) -> tuple[bool, str]:
        """Check if a command is in the allowlist."""
        parts = shlex.split(cmd)
        if not parts:
            return False, "Empty command"

        # Get the base command (handle paths like /usr/bin/python)
        base_cmd = Path(parts[0]).name

        if base_cmd not in self.allowlist:
            return False, f"Command '{base_cmd}' not in allowlist"

        return True, ""

    def _record_call(self, result: ToolCallResult) -> None:
        """Record a tool call via callback if provided."""
        if self.on_tool_call:
            self.on_tool_call(result)

    async def run_shell(self, cmd: str, cwd: str | None = None) -> ToolCallResult:
        """
        Run a shell command in the workspace.

        Args:
            cmd: Command to run
            cwd: Working directory (relative to workspace)

        Returns:
            ToolCallResult with stdout, stderr, exit code
        """
        import time

        start_time = time.monotonic()

        # Check allowlist
        allowed, reason = self._is_command_allowed(cmd)
        if not allowed:
            result = ToolCallResult(
                tool="shell",
                command=cmd,
                success=False,
                exit_code=-1,
                error=reason,
            )
            self._record_call(result)
            return result

        # Determine working directory
        work_dir = self.workspace_dir
        if cwd:
            work_dir = self._resolve_path(cwd)

        try:
            process = await asyncio.create_subprocess_shell(
                cmd,
                cwd=str(work_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "HOME": str(self.workspace_dir)},
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.timeout_s,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                result = ToolCallResult(
                    tool="shell",
                    command=cmd,
                    success=False,
                    exit_code=-1,
                    error=f"Command timed out after {self.timeout_s}s",
                    duration_ms=int((time.monotonic() - start_time) * 1000),
                )
                self._record_call(result)
                return result

            # Truncate output if too large
            stdout_str = stdout.decode("utf-8", errors="replace")[:self.max_output_bytes]
            stderr_str = stderr.decode("utf-8", errors="replace")[:self.max_output_bytes]

            result = ToolCallResult(
                tool="shell",
                command=cmd,
                success=process.returncode == 0,
                exit_code=process.returncode or 0,
                stdout=stdout_str,
                stderr=stderr_str,
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )
            self._record_call(result)
            return result

        except Exception as e:
            result = ToolCallResult(
                tool="shell",
                command=cmd,
                success=False,
                exit_code=-1,
                error=str(e),
                duration_ms=int((time.monotonic() - start_time) * 1000),
            )
            self._record_call(result)
            return result

    async def read_file(self, path: str) -> str:
        """Read a file from the workspace."""
        resolved = self._resolve_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not resolved.is_file():
            raise IsADirectoryError(f"Path is a directory: {path}")

        content = resolved.read_text(encoding="utf-8", errors="replace")

        result = ToolCallResult(
            tool="read_file",
            command=path,
            success=True,
            exit_code=0,
            stdout=f"Read {len(content)} bytes",
        )
        self._record_call(result)

        return content

    async def write_file(self, path: str, content: str) -> None:
        """Write a file to the workspace."""
        resolved = self._resolve_path(path)

        # Ensure parent directory exists
        resolved.parent.mkdir(parents=True, exist_ok=True)

        resolved.write_text(content, encoding="utf-8")

        result = ToolCallResult(
            tool="write_file",
            command=path,
            success=True,
            exit_code=0,
            stdout=f"Wrote {len(content)} bytes",
        )
        self._record_call(result)

    async def list_dir(self, path: str = ".") -> list[str]:
        """List directory contents."""
        resolved = self._resolve_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {path}")

        entries = []
        for entry in sorted(resolved.iterdir()):
            name = entry.name
            if entry.is_dir():
                name += "/"
            entries.append(name)

        result = ToolCallResult(
            tool="list_dir",
            command=path,
            success=True,
            exit_code=0,
            stdout=f"Listed {len(entries)} entries",
        )
        self._record_call(result)

        return entries

    async def file_exists(self, path: str) -> bool:
        """Check if a file exists in the workspace."""
        try:
            resolved = self._resolve_path(path)
            return resolved.exists()
        except PermissionError:
            return False

    async def mkdir(self, path: str) -> None:
        """Create a directory in the workspace."""
        resolved = self._resolve_path(path)
        resolved.mkdir(parents=True, exist_ok=True)

        result = ToolCallResult(
            tool="mkdir",
            command=path,
            success=True,
            exit_code=0,
        )
        self._record_call(result)

    async def delete_file(self, path: str) -> None:
        """Delete a file from the workspace."""
        resolved = self._resolve_path(path)
        if resolved.exists():
            if resolved.is_file():
                resolved.unlink()
            else:
                raise IsADirectoryError(f"Cannot delete directory with delete_file: {path}")

        result = ToolCallResult(
            tool="delete_file",
            command=path,
            success=True,
            exit_code=0,
        )
        self._record_call(result)

    async def copy_file(self, src: str, dst: str) -> None:
        """Copy a file within the workspace."""
        import shutil

        src_resolved = self._resolve_path(src)
        dst_resolved = self._resolve_path(dst)

        if not src_resolved.exists():
            raise FileNotFoundError(f"Source file not found: {src}")

        dst_resolved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_resolved, dst_resolved)

        result = ToolCallResult(
            tool="copy_file",
            command=f"{src} -> {dst}",
            success=True,
            exit_code=0,
        )
        self._record_call(result)

    async def move_file(self, src: str, dst: str) -> None:
        """Move a file within the workspace."""
        import shutil

        src_resolved = self._resolve_path(src)
        dst_resolved = self._resolve_path(dst)

        if not src_resolved.exists():
            raise FileNotFoundError(f"Source file not found: {src}")

        dst_resolved.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src_resolved, dst_resolved)

        result = ToolCallResult(
            tool="move_file",
            command=f"{src} -> {dst}",
            success=True,
            exit_code=0,
        )
        self._record_call(result)

