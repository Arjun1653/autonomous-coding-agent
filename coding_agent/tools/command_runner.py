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
            completed = subprocess.run(
                command,
                cwd=working_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            return CommandResult(
                command=command,
                cwd=working_dir,
                exit_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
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
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                command=command,
                cwd=working_dir,
                exit_code=124,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                skipped=False,
                skip_reason=f"Timed out after {timeout_seconds}s",
            )

