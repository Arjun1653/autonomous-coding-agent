from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from coding_agent.tools.command_runner import CommandRunner, copy_project_snapshot
from coding_agent.tools.test_runner import root_python_tests


_MUTATION_COUNTS = """\
import json
import subprocess
import sys

tool, *options = sys.argv[1:]
subprocess.run([tool, 'run', *options], check=True)
statuses = ('killed', 'survived', 'timeout', 'suspicious', 'skipped', 'untested')
counts = {}
for status in statuses:
    result = subprocess.run([tool, 'result-ids', status], check=True, capture_output=True, text=True)
    ids = result.stdout.split()
    if any(not identifier.isdecimal() for identifier in ids):
        raise ValueError('Unexpected mutmut ID output for ' + status)
    counts[status] = len(ids)
print('CODING_AGENT_MUTATIONS=' + json.dumps(counts))
"""


@dataclass(frozen=True)
class MutationResult:
    ran: bool
    score: float
    killed: int
    survived: int
    total: int
    skip_reason: str = ""

    @property
    def skipped(self) -> bool:
        return not self.ran

    @property
    def passed(self) -> bool:
        return self.ran and (self.total == 0 or self.score > 0.80)

    def summary(self) -> str:
        if not self.ran:
            return f"Mutation testing skipped: {self.skip_reason}"
        if self.total == 0:
            return "Mutation testing completed. No source mutations were generated."
        return (
            f"Mutation score: {self.score:.0%} "
            f"({self.killed} killed / {self.survived} survived / {self.total} total)"
        )


@dataclass(frozen=True)
class CoverageResult:
    ran: bool
    coverage_pct: float
    skip_reason: str = ""

    @property
    def skipped(self) -> bool:
        return not self.ran

    @property
    def passed(self) -> bool:
        return self.ran and self.coverage_pct >= 85.0

    def summary(self) -> str:
        if not self.ran:
            return f"Coverage skipped: {self.skip_reason}"
        return f"Coverage: {self.coverage_pct:.1f}%"


class MutationRunner:
    """Wraps mutmut for Python mutation testing (optional, config-gated)."""

    def __init__(self, runner: CommandRunner | None = None) -> None:
        self.runner = runner or CommandRunner()

    def run(self, project_root: str | Path, timeout: int = 300) -> MutationResult:
        mutmut = self.runner.executable("mutmut")
        if not mutmut:
            return MutationResult(
                ran=False, score=0.0, killed=0, survived=0, total=0,
                skip_reason="mutmut is not installed (pip install mutmut)",
            )
        python = self.runner.executable("python") or self.runner.executable("py")
        if not python or not self.runner.executable("pytest"):
            return MutationResult(
                ran=False, score=0.0, killed=0, survived=0, total=0,
                skip_reason="No test runner found for mutation testing",
            )

        command = [
            python, "-c", _MUTATION_COUNTS, mutmut, "--paths-to-mutate", ".", "--runner", "python -m pytest",
            "--no-progress", "--CI",
            "--paths-to-exclude", "tests,test,__tests__,test_*.py,*_test.py,conftest.py,node_modules,.venv,venv",
        ]
        root = Path(project_root)
        test_files = [path.name for path in root_python_tests(root)]
        if test_files and not any((root / directory).is_dir() for directory in ("tests", "test")):
            command.extend(["--tests-dir", ",".join(test_files)])
        try:
            if self.runner.isolated:
                result = self.runner.run(command, project_root, timeout)
            else:
                with TemporaryDirectory(prefix="coding-agent-mutation-") as directory:
                    snapshot = Path(directory) / "workspace"
                    copy_project_snapshot(Path(project_root).resolve(), snapshot)
                    result = self.runner.run(command, snapshot, timeout)
        except OSError as exc:
            return MutationResult(False, 0.0, 0, 0, 0, f"Mutation workspace could not be prepared: {exc}")
        if result.passed:
            parsed = self._parse_results(result.stdout + result.stderr)
            if parsed.ran:
                return parsed
        detail = result.skip_reason or (result.stderr or result.stdout).strip()[-500:]
        return MutationResult(False, 0.0, 0, 0, 0, detail or "No completed mutation results")

    def _parse_results(self, output: str) -> MutationResult:
        prefix = "CODING_AGENT_MUTATIONS="
        line = next((line for line in reversed(output.splitlines()) if line.startswith(prefix)), None)
        if line:
            try:
                counts = json.loads(line.removeprefix(prefix))
                total = sum(counts.values())
                killed, survived = counts["killed"], counts["survived"]
                if counts["untested"]:
                    return MutationResult(False, 0.0, killed, survived, total, "Mutation run left untested mutants")
                return MutationResult(True, killed / total if total else 0.0, killed, survived, total)
            except (ValueError, KeyError, TypeError):
                pass
        return MutationResult(False, 0.0, 0, 0, 0, "No completed mutation results")


class CoverageRunner:
    """Runs pytest with coverage via pytest-cov (optional)."""

    def __init__(self, runner: CommandRunner | None = None) -> None:
        self.runner = runner or CommandRunner()

    def run(self, project_root: str | Path, timeout: int = 120) -> CoverageResult:
        pytest = self.runner.executable("pytest")
        if not pytest:
            return CoverageResult(ran=False, coverage_pct=0.0, skip_reason="pytest not found")

        result = self.runner.run([pytest, "--cov=.", "--cov-report=term-missing", "-q"], project_root, timeout)
        if not result.passed:
            detail = result.skip_reason or (result.stderr or result.stdout).strip()[-500:]
            return CoverageResult(False, 0.0, detail or "Coverage command failed")
        return self._parse_coverage(result.stdout + result.stderr)

    def _parse_coverage(self, output: str) -> CoverageResult:
        match = re.search(r"^TOTAL\s+\d+\s+\d+\s+(\d+(?:\.\d+)?)%", output, re.MULTILINE)
        if match:
            return CoverageResult(ran=True, coverage_pct=float(match.group(1)))
        return CoverageResult(ran=False, coverage_pct=0.0, skip_reason="Could not parse coverage output")
