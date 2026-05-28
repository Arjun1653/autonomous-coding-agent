from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    cwd: Path
    exit_code: int
    stdout: str
    stderr: str
    skipped: bool = False
    skip_reason: str | None = None

    @property
    def passed(self) -> bool:
        return not self.skipped and self.exit_code == 0


class CommandRunner:
    def run(self, command: list[str], cwd: str | Path, timeout_seconds: int = 120) -> CommandResult:
        working_dir = Path(cwd).resolve()
        try:
            proc = subprocess.Popen(
                command,
                cwd=working_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                return CommandResult(
                    command=command,
                    cwd=working_dir,
                    exit_code=124,
                    stdout=stdout or "",
                    stderr=stderr or "",
                    skipped=False,
                    skip_reason=f"Timed out after {timeout_seconds}s",
                )
            return CommandResult(
                command=command,
                cwd=working_dir,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
            )
        except FileNotFoundError as exc:
            return CommandResult(
                command=command,
                cwd=working_dir,
                exit_code=127,
                stdout="",
                stderr=str(exc),
                skipped=True,
                skip_reason=f"Command not found: {command[0]}",
            )

