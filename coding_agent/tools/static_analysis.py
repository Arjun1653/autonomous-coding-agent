from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from coding_agent.tools.command_runner import CommandResult, CommandRunner


@dataclass(frozen=True)
class AnalysisPlan:
    commands: list[list[str]] = field(default_factory=list)
    skipped_tools: list[str] = field(default_factory=list)


class StaticAnalysisRunner:
    def __init__(self, runner: CommandRunner | None = None) -> None:
        self.runner = runner or CommandRunner()

    def detect(self, project_root: str | Path) -> AnalysisPlan:
        root = Path(project_root)
        commands: list[list[str]] = []
        skipped: list[str] = []

        has_python = any(root.rglob("*.py"))
        has_js_ts = any(root.rglob("*.js")) or any(root.rglob("*.ts")) or any(root.rglob("*.tsx"))

        if has_python:
            self._append_if_available(commands, skipped, "ruff", ["ruff", "check", "."])
            self._append_if_available(commands, skipped, "mypy", ["mypy", "."])
            self._append_if_available(commands, skipped, "bandit", ["bandit", "-r", "."])

        if has_js_ts:
            self._append_if_available(commands, skipped, "eslint", ["eslint", "."])
            if (root / "tsconfig.json").exists():
                self._append_if_available(commands, skipped, "tsc", ["tsc", "--noEmit"])

        self._append_if_available(commands, skipped, "semgrep", ["semgrep", "--config", "auto", "."])

        return AnalysisPlan(commands=commands, skipped_tools=skipped)

    def run(self, project_root: str | Path, timeout_seconds: int = 180) -> list[CommandResult]:
        plan = self.detect(project_root)
        results = [
            self.runner.run(command, project_root, timeout_seconds=timeout_seconds)
            for command in plan.commands
        ]
        if plan.skipped_tools:
            results.append(
                CommandResult(
                    command=[],
                    cwd=Path(project_root).resolve(),
                    exit_code=0,
                    stdout="",
                    stderr="",
                    skipped=True,
                    skip_reason="Unavailable tools: " + ", ".join(plan.skipped_tools),
                )
            )
        if not results:
            results.append(
                CommandResult(
                    command=[],
                    cwd=Path(project_root).resolve(),
                    exit_code=0,
                    stdout="",
                    stderr="",
                    skipped=True,
                    skip_reason="No supported source files detected for static analysis",
                )
            )
        return results

    def _append_if_available(
        self,
        commands: list[list[str]],
        skipped: list[str],
        tool: str,
        command: list[str],
    ) -> None:
        executable = shutil.which(tool)
        if executable:
            commands.append([executable, *command[1:]])
        else:
            skipped.append(tool)

