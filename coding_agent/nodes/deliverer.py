from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from coding_agent.nodes.reviewer import ReviewReport
from coding_agent.nodes.tester import VerificationSummary
from coding_agent.orchestrator.state import TaskSpec


class DeliverySummary(BaseModel):
    task: str
    mode: str
    status: str
    iterations: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    changed_files: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DelivererNode:
    def run(
        self,
        task: TaskSpec,
        iterations: int,
        verification: VerificationSummary,
        review_report: ReviewReport,
        changed_files: list[str] | None = None,
    ) -> DeliverySummary:
        notes: list[str] = []
        if verification.passed:
            notes.append("Test/static-analysis checks passed.")
        else:
            notes.append("Test/static-analysis checks did not fully pass or were skipped.")
        if review_report.passed:
            notes.append("All four review passes passed.")
        else:
            notes.append("One or more review passes failed.")
        return DeliverySummary(
            task=task.raw_input,
            mode=task.mode.value,
            status="passed" if verification.passed and review_report.passed else "failed",
            iterations=iterations,
            changed_files=changed_files or [],
            notes=notes,
        )

