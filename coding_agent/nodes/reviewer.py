from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from coding_agent.config import AppSettings
from coding_agent.orchestrator.state import TaskSpec
from coding_agent.tools.model_clients import ClaudeClient, ModelClient, ModelResponse, OllamaClient, generate_json


class ReviewPass(StrEnum):
    REQUIREMENTS = "requirements_correctness"
    LOGIC = "logic_control_flow"
    SECURITY = "security_safety"
    PERFORMANCE = "performance_robustness"


class ReviewSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewFinding(BaseModel):
    severity: ReviewSeverity = ReviewSeverity.MEDIUM
    location: str = "unknown"
    issue: str
    recommendation: str


class ReviewPassResult(BaseModel):
    review_pass: ReviewPass
    passed: bool
    model_provider: str
    model_name: str
    summary: str
    findings: list[ReviewFinding] = Field(default_factory=list)
    raw_response: str = ""


class ReviewReport(BaseModel):
    passed: bool
    results: list[ReviewPassResult]
    skipped: list[ReviewPass] = Field(default_factory=list)

    @property
    def blocking_findings(self) -> list[ReviewFinding]:
        return [
            finding
            for result in self.results
            if not result.passed
            for finding in result.findings
            if finding.severity
            in {ReviewSeverity.MEDIUM, ReviewSeverity.HIGH, ReviewSeverity.CRITICAL}
        ]


class ReviewerNode:
    def __init__(
        self,
        config: AppSettings,
        local_client: ModelClient | None = None,
        claude_client: ModelClient | None = None,
    ) -> None:
        self.config = config
        self.local_client = local_client or OllamaClient(config.models)
        self.claude_client = claude_client or ClaudeClient(config.models)

    def run(
        self,
        task: TaskSpec,
        changed_files: dict[Path | str, str],
        test_output: str = "",
        static_analysis_output: str = "",
    ) -> ReviewReport:
        skipped = [ReviewPass.PERFORMANCE] if self.config.agent.skip_performance_review else []
        results = [
            self._run_pass(
                review_pass,
                task,
                changed_files,
                test_output=test_output,
                static_analysis_output=static_analysis_output,
            )
            for review_pass in ReviewPass
            if review_pass not in skipped
        ]
        return ReviewReport(passed=all(result.passed for result in results), results=results, skipped=skipped)

    def _run_pass(
        self,
        review_pass: ReviewPass,
        task: TaskSpec,
        changed_files: dict[Path | str, str],
        test_output: str,
        static_analysis_output: str,
    ) -> ReviewPassResult:
        client = self._client_for_pass(review_pass)
        prompt = self._build_prompt(
            review_pass,
            task,
            changed_files,
            test_output=test_output,
            static_analysis_output=static_analysis_output,
        )
        try:
            response = generate_json(client, prompt, self._system_prompt(review_pass), _ModelReviewPayload.model_json_schema())
        except (OSError, ValueError, RuntimeError) as exc:
            return ReviewPassResult(
                review_pass=review_pass, passed=False, model_provider=client.provider, model_name="",
                summary=f"Review provider failed: {str(exc)[:300]}",
            )
        return self._parse_response(review_pass, response)

    def _client_for_pass(self, review_pass: ReviewPass) -> ModelClient:
        if self.config.agent.generation_route == "ollama":
            return self.local_client
        if self.config.agent.generation_route == "claude":
            return self.claude_client
        if review_pass in {ReviewPass.REQUIREMENTS, ReviewPass.LOGIC}:
            return self.local_client
        return self.claude_client

    def _system_prompt(self, review_pass: ReviewPass) -> str:
        return (
            "You are an independent code reviewer inside a local autonomous coding agent. "
            f"Run only the {review_pass.value} pass. Return strict JSON only. "
            "The original request may describe a bug in the pre-change code. Evaluate the current files "
            "below against the requested outcome and cite evidence from those files or the check results."
        )

    def _build_prompt(
        self,
        review_pass: ReviewPass,
        task: TaskSpec,
        changed_files: dict[Path | str, str],
        test_output: str,
        static_analysis_output: str,
    ) -> str:
        checklist = REVIEW_CHECKLISTS[review_pass]
        file_blocks = "\n\n".join(
            f"### {Path(path).as_posix()}\n```text\n{content}\n```"
            for path, content in changed_files.items()
        )
        return (
            f"Original task:\n{task.raw_input}\n\n"
            f"Detected mode: {task.mode.value}\n\n"
            "Requirements:\n"
            + "\n".join(f"- {requirement}" for requirement in task.requirements)
            + "\n\n"
            f"Review pass: {review_pass.value}\n\n"
            "Checklist:\n"
            + "\n".join(f"- {item}" for item in checklist)
            + "\n\n"
            f"Current versions of changed files:\n{file_blocks or '[no changed file content provided]'}\n\n"
            f"Test output:\n{test_output or '[no test output provided]'}\n\n"
            f"Static analysis output:\n{static_analysis_output or '[no static analysis output provided]'}\n\n"
            "Return JSON in this exact shape:\n"
            "{\n"
            '  "passed": true,\n'
            '  "summary": "short review summary",\n'
            '  "findings": [\n'
            "    {\n"
            '      "severity": "medium",\n'
            '      "location": "file.py:10",\n'
            '      "issue": "what is wrong",\n'
            '      "recommendation": "how to fix it"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Use an empty findings array when passed is true."
        )

    def _parse_response(self, review_pass: ReviewPass, response: ModelResponse) -> ReviewPassResult:
        try:
            payload = self._extract_json(response.content)
            parsed = _ModelReviewPayload.model_validate(payload)
            return ReviewPassResult(
                review_pass=review_pass,
                passed=parsed.passed,
                model_provider=response.provider,
                model_name=response.model,
                summary=parsed.summary,
                findings=parsed.findings,
                raw_response=response.content,
            )
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            return ReviewPassResult(
                review_pass=review_pass,
                passed=False,
                model_provider=response.provider,
                model_name=response.model,
                summary=f"Reviewer returned invalid JSON: {exc}",
                findings=[
                    ReviewFinding(
                        severity=ReviewSeverity.HIGH,
                        location="reviewer_output",
                        issue="The review model response could not be parsed as the required JSON schema.",
                        recommendation="Retry the review pass or route it to a stronger model.",
                    )
                ],
                raw_response=response.content,
            )

    def _extract_json(self, content: str) -> dict:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            if stripped.lower().startswith("json"):
                stripped = stripped[4:].strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError("No JSON object found")
        return json.loads(stripped[start : end + 1])


class _ModelReviewPayload(BaseModel):
    passed: bool
    summary: str
    findings: list[ReviewFinding] = Field(default_factory=list)


REVIEW_CHECKLISTS: dict[ReviewPass, list[str]] = {
    ReviewPass.REQUIREMENTS: [
        "Every original requirement is implemented.",
        "No requirement is only partially implemented.",
        "Function signatures, return types, and data structures match the task.",
        "Specified edge cases are handled.",
        "No extra undocumented behavior was introduced.",
    ],
    ReviewPass.LOGIC: [
        "All branches have valid outcomes.",
        "No unreachable code or accidental infinite loops.",
        "No off-by-one errors in loops or indices.",
        "Null, None, undefined, and empty inputs are handled at entry points.",
        "Call sites and type expectations are consistent.",
    ],
    ReviewPass.SECURITY: [
        "No injection vulnerabilities.",
        "No hardcoded secrets, API keys, passwords, or sensitive logs.",
        "User-controlled paths and inputs are validated.",
        "No unsafe deserialization or unsafe command execution.",
        "External calls have timeouts and errors are handled.",
    ],
    ReviewPass.PERFORMANCE: [
        "No avoidable inefficient algorithms for expected input sizes.",
        "Large data is streamed or paginated where appropriate.",
        "External dependencies use retry/backoff where appropriate.",
        "Configuration is externalized instead of hardcoded.",
        "Failure modes degrade gracefully.",
    ],
}

