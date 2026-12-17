from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from coding_agent.tools.command_runner import CommandResult, CommandRunner
from coding_agent.tools.mutation_runner import CoverageResult, CoverageRunner, MutationResult, MutationRunner
from coding_agent.tools.static_analysis import StaticAnalysisRunner
from coding_agent.tools.test_runner import TestRunner


class CheckSummary(BaseModel):
    name: str
    passed: bool
    skipped: bool
    detail: str


class VerificationSummary(BaseModel):
    tests: list[CheckSummary] = Field(default_factory=list)
    static_analysis: list[CheckSummary] = Field(default_factory=list)
    mutation: CheckSummary | None = None
    coverage: CheckSummary | None = None
    require_checks: bool = False
    blockers: list[CheckSummary] = Field(default_factory=list)

    @property
    def failures(self) -> list[CheckSummary]:
        failures = [check for check in [*self.tests, *self.static_analysis] if not check.skipped and not check.passed]
        if self.require_checks:
            for name, checks in (("tests", self.tests), ("static analysis", self.static_analysis)):
                if not any(not check.skipped for check in checks):
                    detail = "; ".join(check.detail for check in checks) or "No checks ran"
                    failures.append(CheckSummary(name=name, passed=False, skipped=False, detail=detail))
        failures.extend(check for check in (self.mutation, self.coverage) if check is not None and not check.passed)
        return [*self.blockers, *failures]

    @property
    def passed(self) -> bool:
        return not self.failures


class TesterNode:
    def __init__(
        self,
        test_runner: TestRunner | None = None,
        static_analysis_runner: StaticAnalysisRunner | None = None,
        mutation_runner: MutationRunner | None = None,
        coverage_runner: CoverageRunner | None = None,
        run_mutation: bool = False,
        run_coverage: bool = False,
        runner: CommandRunner | None = None,
    ) -> None:
        self.test_runner = test_runner or TestRunner(runner)
        self.static_analysis_runner = static_analysis_runner or StaticAnalysisRunner(runner)
        self.mutation_runner = mutation_runner or MutationRunner(runner)
        self.coverage_runner = coverage_runner or CoverageRunner(runner)
        self.run_mutation = run_mutation
        self.run_coverage = run_coverage

    def static_checks(self, project_root: str | Path) -> list[CheckSummary]:
        return [self._summarize("static_analysis", result) for result in self.static_analysis_runner.run(project_root)]

    def run(self, project_root: str | Path, *, analysis: list[CheckSummary] | None = None) -> VerificationSummary:
        tests = [self._summarize("tests", result) for result in self.test_runner.run(project_root)]
        if analysis is None:
            analysis = self.static_checks(project_root)
        mutation_check: CheckSummary | None = None
        coverage_check: CheckSummary | None = None

        python_project = any(Path(project_root).rglob("*.py")) or not (Path(project_root) / "package.json").exists()
        if self.run_mutation and python_project:
            mut = self.mutation_runner.run(project_root)
            mutation_check = self._summarize_mutation(mut)

        if self.run_coverage and python_project:
            cov = self.coverage_runner.run(project_root)
            coverage_check = self._summarize_coverage(cov)

        return VerificationSummary(
            tests=tests,
            static_analysis=analysis,
            mutation=mutation_check,
            coverage=coverage_check,
            require_checks=True,
        )

    def _summarize(self, name: str, result: CommandResult) -> CheckSummary:
        command = " ".join(result.command) if result.command else name
        if result.skipped:
            return CheckSummary(
                name=command,
                passed=False,
                skipped=True,
                detail=result.skip_reason or "Skipped",
            )
        output = (result.stderr or result.stdout).strip()
        return CheckSummary(
            name=command,
            passed=result.exit_code == 0,
            skipped=False,
            detail=output[:1000] if output else f"Exited with {result.exit_code}",
        )

    def _summarize_mutation(self, result: MutationResult) -> CheckSummary:
        return CheckSummary(
            name="mutmut",
            passed=result.passed,
            skipped=result.skipped,
            detail=result.summary(),
        )

    def _summarize_coverage(self, result: CoverageResult) -> CheckSummary:
        return CheckSummary(
            name="coverage",
            passed=result.passed,
            skipped=result.skipped,
            detail=result.summary(),
        )

