from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from coding_agent.tools.command_runner import CommandResult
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

    @property
    def passed(self) -> bool:
        all_checks = [*self.tests, *self.static_analysis]
        blocking_checks = [check for check in all_checks if not check.skipped]
        if not blocking_checks:
            return True  # All tools absent/skipped — nothing failed; treat as pass
        return all(check.passed for check in blocking_checks)


class TesterNode:
    def __init__(
        self,
        test_runner: TestRunner | None = None,
        static_analysis_runner: StaticAnalysisRunner | None = None,
        mutation_runner: MutationRunner | None = None,
        coverage_runner: CoverageRunner | None = None,
        run_mutation: bool = False,
        run_coverage: bool = False,
    ) -> None:
        self.test_runner = test_runner or TestRunner()
        self.static_analysis_runner = static_analysis_runner or StaticAnalysisRunner()
        self.mutation_runner = mutation_runner or MutationRunner()
        self.coverage_runner = coverage_runner or CoverageRunner()
        self.run_mutation = run_mutation
        self.run_coverage = run_coverage

    def run(self, project_root: str | Path) -> VerificationSummary:
        mutation_check: CheckSummary | None = None
        coverage_check: CheckSummary | None = None

        if self.run_mutation:
            mut = self.mutation_runner.run(project_root)
            mutation_check = self._summarize_mutation(mut)

        if self.run_coverage:
            cov = self.coverage_runner.run(project_root)
            coverage_check = self._summarize_coverage(cov)

        return VerificationSummary(
            tests=[self._summarize("tests", result) for result in self.test_runner.run(project_root)],
            static_analysis=[
                self._summarize("static_analysis", result)
                for result in self.static_analysis_runner.run(project_root)
            ],
            mutation=mutation_check,
            coverage=coverage_check,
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

