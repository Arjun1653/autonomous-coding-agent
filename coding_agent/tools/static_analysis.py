from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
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
            self._append_if_available(commands, skipped, "bandit", ["bandit", "-q", "-r", ".", "-f", "json"])

        if has_js_ts:
            self._append_if_available(commands, skipped, "eslint", ["eslint", "."])
            if (root / "tsconfig.json").exists():
                self._append_if_available(commands, skipped, "tsc", ["tsc", "--noEmit"])

        self._append_if_available(commands, skipped, "semgrep", ["semgrep", "--config", "auto", "."])

        return AnalysisPlan(commands=commands, skipped_tools=skipped)

    def run(self, project_root: str | Path, timeout_seconds: int = 180) -> list[CommandResult]:
        plan = self.detect(project_root)
        results = []
        for command in plan.commands:
            result = self.runner.run(command, project_root, timeout_seconds=timeout_seconds)
            if Path(command[0]).stem.casefold() == "bandit" and not result.skipped:
                result = self._summarize_bandit(result)
            results.append(result)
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

    @staticmethod
    def _summarize_bandit(result: CommandResult) -> CommandResult:
        if result.exit_code not in {0, 1}:
            return result
        try:
            payload = json.loads(result.stdout)
            findings = payload["results"]
            errors = payload["errors"]
            issues = [item for item in findings if item["issue_severity"] in {"HIGH", "MEDIUM"}]
        except (ValueError, KeyError, TypeError):
            return result
        lines = [f"Bandit reported {len(issues)} blocking findings and {len(findings) - len(issues)} warnings."]
        lines.extend(
            f"{item.get('filename', '?')}:{item.get('line_number', '?')}: {item.get('issue_text', '')}"
            for item in issues
        )
        lines.extend(f"{item.get('filename', '?')}: {item.get('reason', 'Could not scan file')}" for item in errors)
        return replace(result, exit_code=int(bool(issues or errors)), stdout="\n".join(lines), stderr="")

    def _append_if_available(
        self,
        commands: list[list[str]],
        skipped: list[str],
        tool: str,
        command: list[str],
    ) -> None:
        executable = self.runner.executable(tool)
        if executable:
            commands.append([executable, *command[1:]])
        else:
            skipped.append(tool)

