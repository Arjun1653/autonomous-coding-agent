from __future__ import annotations

import os
import shutil
import stat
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
    isolated = False

    def executable(self, tool: str) -> str | None:
        return shutil.which(tool)

    def run(
        self, command: list[str], cwd: str | Path, timeout_seconds: int = 120,
        *, environment: dict[str, str] | None = None,
    ) -> CommandResult:
        working_dir = Path(cwd).resolve()
        try:
            proc = subprocess.Popen(
                command,
                cwd=working_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, **environment} if environment is not None else None,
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


def copy_project_snapshot(root: Path, destination: Path) -> None:
    ignored = shutil.ignore_patterns(
        ".git", ".env", ".env.*", ".venv", "venv", "__pycache__", ".chroma", "*.pem", "*.key",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", ".mutmut-cache", ".coverage", ".npmrc", ".netrc",
    )

    def ignore(directory: str, names: list[str]) -> set[str]:
        location = Path(directory)
        skipped = ignored(directory, names)
        for name in set(names) - skipped:
            metadata = (location / name).lstat()
            if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                skipped.add(name)
        if location == root / "coding_agent":
            skipped |= {"logs", "output"}
        return skipped

    shutil.copytree(root, destination, ignore=ignore)

