from __future__ import annotations

from dataclasses import dataclass

from coding_agent.nodes.reviewer import ReviewReport
from coding_agent.nodes.tester import VerificationSummary
from coding_agent.orchestrator.state import TaskSpec
from coding_agent.tools.model_clients import ModelClient, ModelResponse


@dataclass(frozen=True)
class FixResult:
    response: ModelResponse
    repeated_failure_key: str


class FixerNode:
    def __init__(self, local_client: ModelClient, escalation_client: ModelClient) -> None:
        self.local_client = local_client
        self.escalation_client = escalation_client

    def run(
        self,
        task: TaskSpec,
        verification: VerificationSummary,
        review_report: ReviewReport,
        attempt: int,
        escalate: bool = False,
        audit_context: str = "",
        prior_attempts: list[str] | None = None,
    ) -> FixResult:
        client = self.escalation_client if escalate else self.local_client
        prompt = self._build_prompt(task, verification, review_report, attempt)
        if prior_attempts:
            prior_lines = "\n".join(
                f"- Attempt {idx}: {item[:400]}" for idx, item in enumerate(prior_attempts, start=1)
            )
            prompt = (
                f"Previous fix attempts that did not resolve the issue (avoid repeating them):\n"
                f"{prior_lines}\n\n{prompt}"
            )
        if audit_context:
            prompt = f"{audit_context}\n\n{prompt}"
        response = client.generate(
            prompt,
            system_prompt=(
                "You are the targeted fixer node for a local coding agent. "
                "Return only a targeted structured JSON patch and avoid unrelated rewrites."
            ),
        )
        return FixResult(response=response, repeated_failure_key=self._failure_key(verification, review_report))

    def _build_prompt(
        self,
        task: TaskSpec,
        verification: VerificationSummary,
        review_report: ReviewReport,
        attempt: int,
    ) -> str:
        failed_checks = [
            f"- {check.name}: {check.detail}"
            for check in [*verification.tests, *verification.static_analysis]
            if not check.skipped and not check.passed
        ]
        findings = [
            f"- {finding.severity.value} {finding.location}: {finding.issue} "
            f"Recommendation: {finding.recommendation}"
            for finding in review_report.blocking_findings
        ]
        return (
            f"Task: {task.raw_input}\n"
            f"Mode: {task.mode.value}\n"
            f"Fix attempt: {attempt}\n\n"
            "Failed checks:\n"
            + ("\n".join(failed_checks) if failed_checks else "- none")
            + "\n\nReview findings:\n"
            + ("\n".join(findings) if findings else "- none")
            + "\n\nReturn a targeted fix as strict JSON only, using this schema:\n"
            "{\n"
            '  "summary": "short summary of the fix",\n'
            '  "operations": [\n'
            "    {\n"
            '      "operation": "create|replace|append",\n'
            '      "path": "relative/path/from/project/root.py",\n'
            '      "content": "complete file content for create/replace, appended text for append"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Use relative paths only. Do not include destructive deletes or moves."
        )

    def _failure_key(self, verification: VerificationSummary, review_report: ReviewReport) -> str:
        check_bits = [
            f"{check.name}:{check.detail[:120]}"
            for check in [*verification.tests, *verification.static_analysis]
            if not check.skipped and not check.passed
        ]
        finding_bits = [
            f"{finding.location}:{finding.issue[:120]}" for finding in review_report.blocking_findings
        ]
        return "|".join([*check_bits, *finding_bits]) or "no_blocking_failure"
