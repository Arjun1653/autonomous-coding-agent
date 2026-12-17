from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from coding_agent.tools.command_runner import CommandResult, CommandRunner


@dataclass(frozen=True)
class TestPlan:
    commands: list[list[str]] = field(default_factory=list)
    reason: str = ""


def is_test_path(path: str) -> bool:
    file = Path(path)
    return (
        any(part in {"test", "tests", "__tests__"} for part in file.parts[:-1])
        or file.stem.startswith("test_")
        or file.stem.endswith(("_test", ".test", ".spec"))
    )


def root_python_tests(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("*.py") if path.is_file() and is_test_path(path.name))


class TestRunner:
    def __init__(self, runner: CommandRunner | None = None) -> None:
        self.runner = runner or CommandRunner()

    def detect(self, project_root: str | Path) -> TestPlan:
        root = Path(project_root)
        commands: list[list[str]] = []
        reasons: list[str] = []

        package_json = root / "package.json"
        python_directories = (root / "test", root / "tests")
        if (root / "pyproject.toml").exists() or (root / "pytest.ini").exists() or root_python_tests(root) or any(
            directory.is_dir() and (not package_json.exists() or any(directory.rglob("*.py")))
            for directory in python_directories
        ):
            pytest_command = self.runner.executable("pytest")
            python_command = self.runner.executable("python") or self.runner.executable("py")
            if pytest_command:
                commands.append([pytest_command])
                reasons.append("Detected Python tests and pytest executable")
            elif python_command:
                commands.append([python_command, "-m", "pytest"])
                reasons.append("Detected Python tests and Python executable")
            else:
                reasons.append("Detected Python tests, but no Python or pytest executable is on PATH")

        if package_json.exists():
            npm_command = self.runner.executable("npm")
            if npm_command and self._package_has_test_script(package_json):
                commands.append([npm_command, "test"])
                reasons.append("Detected package.json test script")
            elif not npm_command:
                reasons.append("Detected package.json, but npm is not on PATH")
            else:
                reasons.append("Detected package.json without a test script")

        if not commands and not reasons:
            reasons.append("No supported test framework detected")

        return TestPlan(commands=commands, reason="; ".join(reasons))

    def run(self, project_root: str | Path, timeout_seconds: int = 120) -> list[CommandResult]:
        plan = self.detect(project_root)
        if not plan.commands:
            return [
                CommandResult(
                    command=[],
                    cwd=Path(project_root).resolve(),
                    exit_code=0,
                    stdout="",
                    stderr="",
                    skipped=True,
                    skip_reason=plan.reason,
                )
            ]
        return [
            self.runner.run(command, project_root, timeout_seconds=timeout_seconds)
            for command in plan.commands
        ]

    def _package_has_test_script(self, package_json: Path) -> bool:
        try:
            payload = json.loads(package_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        scripts = payload.get("scripts", {})
        return isinstance(scripts, dict) and bool(scripts.get("test"))

