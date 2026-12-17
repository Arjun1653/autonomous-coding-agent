from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, StrictBool

from coding_agent.nodes.reviewer import ReviewFinding, ReviewReport
from coding_agent.nodes.tester import VerificationSummary
from coding_agent.orchestrator.state import TaskSpec
from coding_agent.tools.model_clients import ClaudeClient, ModelClient


class FinalReview(BaseModel):
    status: Literal["passed", "rejected", "unavailable"]
    summary: str
    findings: list[ReviewFinding] = Field(default_factory=list)


class _Verdict(BaseModel):
    passed: StrictBool
    summary: str = Field(min_length=1)
    findings: list[ReviewFinding]


class FinalReviewer:
    def __init__(self, client: ModelClient) -> None:
        self.client = client

    def run(
        self, task: TaskSpec, approved_design: str, diff: str, verification: VerificationSummary,
        local_review: ReviewReport, audit_status: str = "",
    ) -> FinalReview:
        checks = [*verification.tests, *verification.static_analysis, verification.mutation, verification.coverage]
        evidence = {
            "request": task.raw_input,
            "requirements": task.requirements,
            "constraints": task.constraints,
            "approved_design": approved_design,
            "checks": [f"{check.name} {'skipped' if check.skipped else 'passed'}" for check in checks if check],
            "local_reviews": [result.review_pass.value for result in local_review.results],
            "skipped_local_reviews": local_review.skipped,
            "audit_status": audit_status,
            "final_diff": diff,
        }
        instructions = (
            "Perform one final acceptance review of locally verified work against the approved scope. "
            "Review correctness, regressions, and security. Base findings on evidence in the submitted changes. "
            "Reject only for material issues. Return JSON with passed (boolean), summary (string), and findings "
            "(list of objects with severity, location, issue, and recommendation). Give no findings on acceptance."
        )
        try:
            prompt = json.dumps(evidence, ensure_ascii=False)
            if isinstance(self.client, ClaudeClient):
                response = self.client.generate(prompt, system_prompt=instructions, max_tokens=1024)
            else:
                response = self.client.generate(prompt, system_prompt=instructions)
            content = response.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            verdict = _Verdict.model_validate_json(content)
        except (OSError, RuntimeError, ValueError) as exc:
            return FinalReview(status="unavailable", summary=f"Claude final review could not be completed. {str(exc)[:240]}")

        return FinalReview(
            status="passed" if verdict.passed and not verdict.findings else "rejected",
            summary=verdict.summary,
            findings=verdict.findings,
        )
