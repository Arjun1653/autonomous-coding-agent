from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from coding_agent.memory.project_index import IndexedFile, ProjectIndex
from coding_agent.nodes.reviewer import ReviewSeverity
from coding_agent.tools.dependency_graph import DependencyGraphBuilder
from coding_agent.tools.model_clients import ModelClient, ModelResponse, generate_json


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
    complete: bool = True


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
    cross_file_result: FileAuditResult | None = None
    resolved_findings: list[AuditFinding] = Field(default_factory=list)
    unconfirmed_findings: list[AuditFinding] = Field(default_factory=list)
    delivery_status: str | None = None
    stop_reason: str | None = None
    iterations: int = 0
    elapsed_seconds: float = 0.0
    checkpoints: int = 0
    detected_findings: list[AuditFinding] = Field(default_factory=list)
    scan_complete: bool = True

    @property
    def results(self) -> list[FileAuditResult]:
        return [*self.file_results, self.cross_file_result] if self.cross_file_result else self.file_results

    @property
    def findings(self) -> list[AuditFinding]:
        return [finding for result in self.results for finding in result.findings]

    @property
    def complete(self) -> bool:
        return self.scan_complete and self.files_scanned > 0 and all(result.complete for result in self.results)

    @property
    def passed(self) -> bool:
        if self.delivery_status is not None:
            return self.delivery_status == "passed"
        return self.complete and self.issues_remaining == 0 and all(r.passed for r in self.results)


@dataclass
class AuditHistory:
    seen: dict[tuple[str, str, str], AuditFinding] = field(default_factory=dict)
    outstanding: dict[tuple[str, str, str], AuditFinding] = field(default_factory=dict)
    clean_passes: int = 0

    def record_scan(self, report: AuditReport) -> None:
        current = {(f.file, f.location, f.issue): f for f in report.findings}
        self.seen.update(current)
        if report.complete:
            self.outstanding = current
        else:
            report.unconfirmed_findings = [
                finding for key, finding in self.outstanding.items() if key not in current
            ]
            self.outstanding.update(current)
        report.resolved_findings = [
            finding for key, finding in self.seen.items() if key not in self.outstanding
        ]
        report.issues_found = len(self.seen)
        report.detected_findings = list(self.seen.values())
        report.issues_fixed = len(report.resolved_findings)
        report.issues_remaining = len(self.outstanding)
        self.clean_passes = self.clean_passes + 1 if report.passed else 0
        report.clean_passes = self.clean_passes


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

    def run(
        self, project_index: ProjectIndex, *, checkpoint: Callable[[], None] | None = None,
        on_file: Callable[[list[FileAuditResult], int], None] | None = None,
    ) -> AuditReport:
        ordered_files = self._ordered_files(project_index)
        file_results = []
        for indexed_file in ordered_files:
            if checkpoint:
                checkpoint()
            file_results.append(self._audit_file(indexed_file))
            if on_file:
                on_file(file_results, len(ordered_files))
        if checkpoint:
            checkpoint()
        cross = self._cross_file_review(project_index, file_results)
        count = sum(len(result.findings) for result in [*file_results, cross])
        report = AuditReport(
            project_root=project_index.root,
            files_scanned=len(file_results),
            issues_found=count,
            issues_remaining=count,
            file_results=file_results,
            cross_file_summary=cross.summary,
            cross_file_result=cross,
        )
        report.clean_passes = int(report.passed)
        return report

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
            f"Iterations: {report.iterations}",
            f"Elapsed seconds: {report.elapsed_seconds:.1f}",
            f"Git checkpoints: {report.checkpoints}",
            *([f"Delivery: {report.delivery_status}"] if report.delivery_status else []),
            *([report.stop_reason] if report.stop_reason else []),
            "",
            "## Cross-File Summary",
            "",
            report.cross_file_summary or "No cross-file summary provided.",
            "",
            "## Findings",
            "",
        ]
        for result in report.results:
            if not result.complete:
                lines.append(f"Incomplete review of {result.file}: {result.summary}")
        if not report.files_scanned:
            lines.append("No project files were scanned.")
        findings = report.findings
        if not findings and not report.unconfirmed_findings:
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
        if report.unconfirmed_findings:
            lines.extend(["", "## Findings awaiting a complete rescan", ""])
            lines.extend(f"- {f.file} ({f.location}): {f.issue}" for f in report.unconfirmed_findings)
        if report.resolved_findings:
            lines.extend(["", "## Resolved findings", ""])
            lines.extend(f"- {f.file} ({f.location}): {f.issue}" for f in report.resolved_findings)
        if report.detected_findings:
            lines.extend(["", "## Findings by category", ""])
            for category in sorted({finding.category for finding in report.detected_findings}):
                found = sum(finding.category == category for finding in report.detected_findings)
                resolved = sum(finding.category == category for finding in report.resolved_findings)
                lines.append(f"- {category}: {found} found, {resolved} resolved")
        return "\n".join(lines).rstrip() + "\n"

    def write_report(self, report: AuditReport, output_dir: str | Path) -> Path:
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = report.generated_at.strftime("%Y%m%d-%H%M%S-%f")
        path = target_dir / f"audit-{timestamp}.md"
        path.write_text(self.to_markdown(report), encoding="utf-8")
        return path

    def _ordered_files(self, project_index: ProjectIndex) -> list[IndexedFile]:
        graph = self.dependency_graph_builder.build(project_index)
        ordered_paths = graph.leaves_first()
        by_path = {indexed_file.relative_path: indexed_file for indexed_file in project_index.files}
        return [by_path[path] for path in ordered_paths if path in by_path]

    def _audit_file(self, indexed_file: IndexedFile) -> FileAuditResult:
        name = indexed_file.relative_path.as_posix()
        try:
            source = indexed_file.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return FileAuditResult(file=name, passed=False, complete=False, summary=str(exc))
        prompt = self._file_prompt(indexed_file, source)
        response = generate_json(
            self.local_client,
            prompt,
            system_prompt="You are a codebase audit reviewer. Return strict JSON only.",
            schema=_FileAuditPayload.model_json_schema(),
        )
        return self._parse_response(name, response)

    def _cross_file_review(
        self,
        project_index: ProjectIndex,
        file_results: list[FileAuditResult],
    ) -> FileAuditResult:
        prompt = (
            "Summarize cross-file risks in this project audit. "
            "Focus on dependency, contract, shared-state, and security interactions. "
            "Return JSON with passed, summary and findings. Each finding requires severity, "
            "category, file (project-relative path), location, issue and recommendation. "
            "Return an empty findings array when clean.\n\n"
            f"Languages: {project_index.languages}\n"
            "Files:\n"
            + "\n".join(
                f"- {item.relative_path}: imports={item.imports}, symbols={item.symbols}"
                for item in project_index.files
            )
            + "\nFile reviews:\n" + "\n".join(f"- {r.file}: {r.summary}" for r in file_results)
        )
        response = generate_json(
            self.cross_file_client,
            prompt,
            system_prompt="You are a cross-file code audit reviewer. Return strict JSON only.",
            schema=_FileAuditPayload.model_json_schema(),
        )
        return self._parse_response("cross-file review", response)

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

    def _parse_response(
        self,
        name: str,
        response: ModelResponse,
    ) -> FileAuditResult:
        try:
            payload = self._extract_json(response.content)
            parsed = _FileAuditPayload.model_validate(payload)
            if not parsed.passed and not parsed.findings:
                raise ValueError("Failed audit did not identify a finding")
            return FileAuditResult(
                file=name,
                passed=parsed.passed and not parsed.findings,
                summary=parsed.summary,
                findings=parsed.findings,
                model_provider=response.provider,
                model_name=response.model,
                raw_response=response.content,
            )
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            return FileAuditResult(
                file=name,
                passed=False,
                complete=False,
                summary=f"Audit model returned invalid JSON: {exc}",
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


class _FileAuditPayload(BaseModel):
    passed: bool
    summary: str
    findings: list[AuditFinding]

