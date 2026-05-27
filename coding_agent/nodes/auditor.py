from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from coding_agent.memory.project_index import IndexedFile, ProjectIndex
from coding_agent.nodes.reviewer import ReviewSeverity
from coding_agent.tools.dependency_graph import DependencyGraphBuilder
from coding_agent.tools.model_clients import ModelClient, ModelResponse


class AuditFinding(BaseModel):
    severity: ReviewSeverity = ReviewSeverity.MEDIUM
    category: str = "unknown"
    file: str
    location: str = "unknown"
    issue: str
    recommendation: str


class FileAuditResult(BaseModel):
    file: str
    passed: bool
    summary: str
    findings: list[AuditFinding] = Field(default_factory=list)
    model_provider: str = ""
    model_name: str = ""
    raw_response: str = ""


class AuditReport(BaseModel):
    project_root: Path
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    files_scanned: int
    issues_found: int
    issues_fixed: int = 0
    issues_remaining: int
    clean_passes: int = 0
    file_results: list[FileAuditResult] = Field(default_factory=list)
    cross_file_summary: str = ""

    @property
    def passed(self) -> bool:
        return self.issues_remaining == 0


class AuditorNode:
    def __init__(
        self,
        local_client: ModelClient,
        cross_file_client: ModelClient,
        dependency_graph_builder: DependencyGraphBuilder | None = None,
    ) -> None:
        self.local_client = local_client
        self.cross_file_client = cross_file_client
        self.dependency_graph_builder = dependency_graph_builder or DependencyGraphBuilder()

    def run(self, project_index: ProjectIndex) -> AuditReport:
        ordered_files = self._ordered_files(project_index)
        file_results = [self._audit_file(indexed_file) for indexed_file in ordered_files]
        findings = [finding for result in file_results for finding in result.findings]
        cross_file_summary = self._cross_file_summary(project_index, file_results)
        return AuditReport(
            project_root=project_index.root,
            files_scanned=len(file_results),
            issues_found=len(findings),
            issues_remaining=len(findings),
            clean_passes=1 if not findings else 0,
            file_results=file_results,
            cross_file_summary=cross_file_summary,
        )

    def to_markdown(self, report: AuditReport) -> str:
        lines = [
            "# Audit Report",
            "",
            f"Project root: `{report.project_root}`",
            f"Files scanned: {report.files_scanned}",
            f"Issues found: {report.issues_found}",
            f"Issues fixed: {report.issues_fixed}",
            f"Issues remaining: {report.issues_remaining}",
            f"Clean passes: {report.clean_passes}",
            "",
            "## Cross-File Summary",
            "",
            report.cross_file_summary or "No cross-file summary provided.",
            "",
            "## Findings",
            "",
        ]
        findings = [finding for result in report.file_results for finding in result.findings]
        if not findings:
            lines.append("No findings.")
        for finding in findings:
            lines.extend(
                [
                    f"### {finding.severity.value.upper()} - {finding.file}",
                    "",
                    f"Category: {finding.category}",
                    f"Location: {finding.location}",
                    f"Issue: {finding.issue}",
                    f"Recommendation: {finding.recommendation}",
                    "",
                ]
            )
        return "\n".join(lines).rstrip() + "\n"

    def write_report(self, report: AuditReport, output_dir: str | Path) -> Path:
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = report.generated_at.strftime("%Y%m%d-%H%M%S")
        path = target_dir / f"audit-{timestamp}.md"
        path.write_text(self.to_markdown(report), encoding="utf-8")
        return path

    def _ordered_files(self, project_index: ProjectIndex) -> list[IndexedFile]:
        graph = self.dependency_graph_builder.build(project_index)
        ordered_paths = graph.leaves_first()
        by_path = {indexed_file.relative_path: indexed_file for indexed_file in project_index.files}
        return [by_path[path] for path in ordered_paths if path in by_path]

    def _audit_file(self, indexed_file: IndexedFile) -> FileAuditResult:
        source = self._read_file(indexed_file.path)
        prompt = self._file_prompt(indexed_file, source)
        response = self.local_client.generate(
            prompt,
            system_prompt="You are a codebase audit reviewer. Return strict JSON only.",
        )
        return self._parse_file_response(indexed_file, response)

    def _cross_file_summary(
        self,
        project_index: ProjectIndex,
        file_results: list[FileAuditResult],
    ) -> str:
        prompt = (
            "Summarize cross-file risks in this project audit. "
            "Focus on dependency, contract, shared-state, and security interactions.\n\n"
            f"Languages: {project_index.languages}\n"
            "Files:\n"
            + "\n".join(
                f"- {result.file}: passed={result.passed}, findings={len(result.findings)}"
                for result in file_results
            )
        )
        response = self.cross_file_client.generate(
            prompt,
            system_prompt="You are a cross-file code audit reviewer. Return concise text.",
        )
        return response.content.strip()

    def _file_prompt(self, indexed_file: IndexedFile, source: str) -> str:
        return (
            f"Audit file: {indexed_file.relative_path.as_posix()}\n"
            f"Language: {indexed_file.language}\n"
            f"Imports: {', '.join(indexed_file.imports) or 'none'}\n"
            f"Symbols: {', '.join(indexed_file.symbols) or 'none'}\n\n"
            "Checklist categories: runtime errors, logic flaws, security vulnerabilities, "
            "performance issues, structural problems, and edge cases.\n\n"
            f"Source:\n```text\n{source}\n```\n\n"
            "Return JSON in this exact shape:\n"
            "{\n"
            '  "passed": true,\n'
            '  "summary": "short file audit summary",\n'
            '  "findings": [\n'
            "    {\n"
            '      "severity": "medium",\n'
            '      "category": "runtime|logic|security|performance|structural|edge_case",\n'
            f'      "file": "{indexed_file.relative_path.as_posix()}",\n'
            '      "location": "file.py:10",\n'
            '      "issue": "what is wrong",\n'
            '      "recommendation": "how to fix it"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Use an empty findings array when passed is true."
        )

    def _parse_file_response(
        self,
        indexed_file: IndexedFile,
        response: ModelResponse,
    ) -> FileAuditResult:
        try:
            payload = self._extract_json(response.content)
            parsed = _FileAuditPayload.model_validate(payload)
            findings = [
                finding.model_copy(update={"file": finding.file or indexed_file.relative_path.as_posix()})
                for finding in parsed.findings
            ]
            return FileAuditResult(
                file=indexed_file.relative_path.as_posix(),
                passed=parsed.passed,
                summary=parsed.summary,
                findings=findings,
                model_provider=response.provider,
                model_name=response.model,
                raw_response=response.content,
            )
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            return FileAuditResult(
                file=indexed_file.relative_path.as_posix(),
                passed=False,
                summary=f"Audit model returned invalid JSON: {exc}",
                findings=[
                    AuditFinding(
                        severity=ReviewSeverity.HIGH,
                        category="structural",
                        file=indexed_file.relative_path.as_posix(),
                        location="auditor_output",
                        issue="The audit model response could not be parsed as required JSON.",
                        recommendation="Retry this file audit or route it to a stronger model.",
                    )
                ],
                model_provider=response.provider,
                model_name=response.model,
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

    def _read_file(self, path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return f"[unreadable file: {exc}]"


class _FileAuditPayload(BaseModel):
    passed: bool
    summary: str
    findings: list[AuditFinding] = Field(default_factory=list)

