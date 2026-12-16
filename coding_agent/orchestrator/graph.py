from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from coding_agent.config import AppSettings
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.context_injector import ContextInjector
from coding_agent.memory.preferences import PreferenceMemory
from coding_agent.memory.project_index import ProjectIndex, ProjectIndexer
from coding_agent.nodes.auditor import AuditHistory, AuditReport, AuditorNode
from coding_agent.nodes.deliverer import DelivererNode, DeliverySummary
from coding_agent.nodes.fixer import FixerNode, FixResult
from coding_agent.nodes.generator import GeneratorNode
from coding_agent.nodes.parser import ParserNode
from coding_agent.nodes.planner import ExecutionPlan, PlannerNode
from coding_agent.nodes.reviewer import ReviewReport, ReviewerNode, ReviewSeverity
from coding_agent.nodes.tester import CheckSummary, TesterNode, VerificationSummary
from coding_agent.orchestrator.iteration_logger import IterationLogger
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.session_context import SessionContext
from coding_agent.orchestrator.state import OperatingMode, TaskSpec
from coding_agent.tools.git_manager import GitManager
from coding_agent.tools.dep_auditor import DependencyAuditError
from coding_agent.tools.structured_patch import StructuredPatchApplier, StructuredPatchError


class LoopStatus(str):
    pass


@dataclass
class DependencyChecks:
    notes: list[str] = field(default_factory=list)
    rejection: str = ""


class AgentLoopResult(BaseModel):
    session_id: str
    task: TaskSpec
    plan: ExecutionPlan
    status: str
    iterations: int
    generation: str
    verification: VerificationSummary
    review_report: ReviewReport
    delivery: DeliverySummary
    fix_attempts: list[str] = Field(default_factory=list)
    patch_events: list[str] = Field(default_factory=list)
    dependency_notes: list[str] = Field(default_factory=list)
    git_events: list[str] = Field(default_factory=list)
    unresolved_report: str | None = None
    audit_report: AuditReport | None = None
    audit_report_path: Path | None = None
    log_path: Path


@dataclass
class AgentLoop:
    config: AppSettings
    project_root: Path
    parser: ParserNode | None = None
    indexer: ProjectIndexer | None = None
    planner: PlannerNode | None = None
    generator: GeneratorNode | None = None
    tester: TesterNode | None = None
    reviewer: ReviewerNode | None = None
    fixer: FixerNode | None = None
    deliverer: DelivererNode | None = None
    logger: IterationLogger | None = None
    router: ModelRouter | None = None
    patch_applier: StructuredPatchApplier | None = None
    git_manager: GitManager | None = None
    auditor: AuditorNode | None = None
    memory_store: ChromaStore | None = None
    context_injector: ContextInjector | None = None
    preference_memory: PreferenceMemory | None = None
    session_context: SessionContext | None = None
    _failure_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.router = self.router or ModelRouter(self.config)
        self.parser = self.parser or ParserNode(self.project_root)
        self.indexer = self.indexer or ProjectIndexer(self.config.project_index)
        self.planner = self.planner or PlannerNode()
        self.generator = self.generator or GeneratorNode(self.router)
        self.tester = self.tester or TesterNode(
            run_mutation=self.config.tools.mutation_testing,
            run_coverage=self.config.tools.mutation_testing,
        )
        secondary_client = (
            self.router.local_client
            if self.config.agent.generation_route == "ollama"
            else self.router.claude_client
        )
        self.reviewer = self.reviewer or ReviewerNode(self.config)
        self.fixer = self.fixer or FixerNode(self.router.local_client, secondary_client)
        self.deliverer = self.deliverer or DelivererNode()
        self.logger = self.logger or IterationLogger(self.config.app.logs_dir)
        self.patch_applier = self.patch_applier or StructuredPatchApplier(self.project_root)
        self.git_manager = self.git_manager or GitManager(self.project_root)
        self.auditor = self.auditor or AuditorNode(self.router.local_client, secondary_client)
        if self.memory_store is None:
            self.memory_store = ChromaStore(self.config.memory, self.project_root)
        elif self.memory_store.project_root not in (None, self.project_root):
            raise ValueError("Memory store belongs to a different project root")
        if self.context_injector is None:
            self.context_injector = ContextInjector(self.memory_store, top_k=self.config.memory.top_k)
        if self.preference_memory is None:
            self.preference_memory = PreferenceMemory(
                store=self.memory_store,
                extractor_client=self.router.local_client,
                project=self.memory_store.project,
            )

    def run(self, user_input: str, changed_files: dict[str, str] | None = None) -> AgentLoopResult:
        self._failure_counts.clear()
        session_id = uuid4().hex[:12]
        task = self.parser.run(user_input).task
        self.logger.write_event(session_id, "task_parsed", task.model_dump(mode="json"))

        project_index = None
        if task.mode in {OperatingMode.FEATURE, OperatingMode.TARGETED_DEBUG, OperatingMode.FULL_AUDIT}:
            project_index = self.indexer.build(self.project_root)
            self.logger.write_event(
                session_id,
                "project_indexed",
                {"files": len(project_index.files), "languages": project_index.languages},
            )

        plan = self.planner.run(task, project_index=project_index)
        self.logger.write_event(session_id, "plan_created", plan.model_dump(mode="json"))

        if task.mode == OperatingMode.FULL_AUDIT:
            return self._run_audit(session_id, task, plan, project_index, dict(changed_files or {}))

        memory_context = self.context_injector.build_context(task) if self.context_injector else ""
        if memory_context:
            self.logger.write_event(session_id, "memory_context_injected", {"length": len(memory_context)})
        if self.session_context is not None:
            loop_ctx = self.session_context.format_for_loop()
            if loop_ctx:
                memory_context = f"{memory_context}\n\n{loop_ctx}".strip() if memory_context else loop_ctx

        generation = self.generator.run(
            plan,
            user_input=user_input,
            project_root=self.project_root,
            project_index=project_index,
            memory_context=memory_context,
        )
        self.logger.write_event(
            session_id,
            "generation_completed",
            {
                "provider": generation.response.provider,
                "model": generation.response.model,
                "content": generation.response.content,
            },
        )

        effective_changed_files = changed_files or {"generated_plan.txt": generation.response.content}
        fix_attempts: list[str] = []
        patch_events: list[str] = []
        dependencies = DependencyChecks()

        # Apply the generator's output as an initial patch if it is valid JSON
        try:
            files = self._apply_patch(session_id, generation.response.content, 1, patch_events, dependencies)
            effective_changed_files = files if files is not None else dict(changed_files or {})
        except StructuredPatchError:
            pass  # generator produced a plan, not a patch — fixer loop will write the code

        verification, review_report = self._verify(session_id, task, effective_changed_files, 1, dependencies)

        iterations = 1
        while (
            (not verification.passed or not review_report.passed)
            and iterations < self.config.agent.max_iterations
        ):
            failure_key = self.fixer._failure_key(verification, review_report)
            self._failure_counts[failure_key] = self._failure_counts.get(failure_key, 0) + 1
            escalate = self._failure_counts[failure_key] >= self.config.agent.repeated_fix_escalation_count
            fix_kwargs = {"escalate": escalate}
            if fix_attempts:
                fix_kwargs["prior_attempts"] = fix_attempts[-5:]
            fix = self.fixer.run(task, verification, review_report, iterations, **fix_kwargs)
            patch_files = {}
            patch_applied = self._apply_fix(
                session_id, iterations, fix, failure_key, escalate, fix_attempts, patch_events, patch_files, dependencies
            )
            if patch_applied:
                effective_changed_files = patch_files
            iterations += 1
            if not patch_applied and not dependencies.rejection:
                continue

            verification, review_report = self._verify(session_id, task, effective_changed_files, iterations, dependencies)

        unresolved_report = None
        if not verification.passed or not review_report.passed:
            unresolved_report = self._unresolved_report(iterations, verification, review_report)
            self.logger.write_event(session_id, "unresolved", {"report": unresolved_report})

        delivery = self.deliverer.run(
            task,
            iterations=iterations,
            verification=verification,
            review_report=review_report,
            changed_files=list(effective_changed_files),
        )
        git_events = self._finish_delivery(session_id, task, delivery, generation.response.content)
        if self.session_context is not None:
            self.session_context.record_loop_run(
                task.summary, delivery.status, iterations, list(effective_changed_files)
            )

        return AgentLoopResult(
            session_id=session_id,
            task=task,
            plan=plan,
            status=delivery.status,
            iterations=iterations,
            generation=generation.response.content,
            verification=verification,
            review_report=review_report,
            delivery=delivery,
            fix_attempts=fix_attempts,
            patch_events=patch_events,
            dependency_notes=dependencies.notes,
            git_events=git_events,
            unresolved_report=unresolved_report,
            log_path=self.config.app.logs_dir / f"session-{session_id}.jsonl",
        )

    def _run_audit(
        self, session_id: str, task: TaskSpec, plan: ExecutionPlan, index: ProjectIndex,
        changed_files: dict[str, str],
    ) -> AgentLoopResult:
        history = AuditHistory()
        required = self.config.agent.audit_clean_passes_required
        limit = self.config.agent.max_iterations
        fix_attempts: list[str] = []
        patch_events: list[str] = []
        failure_counts: dict[str, int] = {}
        dependencies = DependencyChecks()
        for iteration in range(1, limit + 1):
            if iteration > 1:
                index = self.indexer.build(self.project_root)
            report = self.auditor.run(index)
            history.record_scan(report)
            self.logger.write_event(session_id, "audit_scanned", {
                "iteration": iteration, "files_scanned": report.files_scanned,
                "issues_remaining": report.issues_remaining, "clean_passes": report.clean_passes,
            })
            verification, review = self._verify(
                session_id, task, changed_files, iteration, dependencies, audit_summary=self.auditor.to_markdown(report)
            )
            checks_passed = verification.passed and review.passed
            if (checks_passed and report.clean_passes >= required) or iteration == limit:
                break
            if not report.complete:
                continue
            if report.passed and checks_passed:
                continue  # Confirm with another full scan of the same workspace.

            audit_context = self._audit_fix_context(report, index)
            failure_key = repr(sorted(history.outstanding)) + self.fixer._failure_key(verification, review)
            failure_counts[failure_key] = failure_counts.get(failure_key, 0) + 1
            escalate = failure_counts[failure_key] >= self.config.agent.repeated_fix_escalation_count
            fix_kwargs = {"escalate": escalate, "audit_context": audit_context}
            if fix_attempts:
                fix_kwargs["prior_attempts"] = fix_attempts[-5:]
            fix = self.fixer.run(task, verification, review, iteration, **fix_kwargs)
            if self._apply_fix(session_id, iteration, fix, failure_key, escalate,
                               fix_attempts, patch_events, changed_files, dependencies):
                history.clean_passes = 0

        delivery = self.deliverer.run(task, iteration, verification, review, list(changed_files))
        progress = f"Audit recorded {report.clean_passes}/{required} consecutive clean scans."
        delivery.notes.append(progress)
        if report.clean_passes < required:
            delivery.status = "failed"
        unresolved = None
        if delivery.status == "failed":
            details = [progress, *(f"{f.file} ({f.location}): {f.issue}" for f in history.outstanding.values())]
            details.extend(f"{r.file}: {r.summary}" for r in report.results if not r.complete)
            if not report.files_scanned:
                details.append("No project files were scanned.")
            unresolved = " ".join([self._unresolved_report(iteration, verification, review), *details])
            self.logger.write_event(session_id, "unresolved", {"report": unresolved})
        report.delivery_status = delivery.status
        report.stop_reason = unresolved
        path = self.auditor.write_report(report, self.config.app.output_dir)
        self.logger.write_event(session_id, "audit_completed", {
            "files_scanned": report.files_scanned, "issues_found": report.issues_found,
            "issues_remaining": report.issues_remaining, "clean_passes": report.clean_passes,
            "report_path": str(path),
        })
        summary = self.auditor.to_markdown(report)
        git_events = self._finish_delivery(session_id, task, delivery, summary)
        if self.session_context is not None:
            self.session_context.record_loop_run(
                task.summary, delivery.status, iteration, list(changed_files)
            )
        return AgentLoopResult(
            session_id=session_id, task=task, plan=plan, status=delivery.status,
            iterations=iteration, generation=summary, verification=verification,
            review_report=review, delivery=delivery, fix_attempts=fix_attempts,
            patch_events=patch_events, git_events=git_events, unresolved_report=unresolved,
            dependency_notes=dependencies.notes,
            audit_report=report, audit_report_path=path,
            log_path=self.config.app.logs_dir / f"session-{session_id}.jsonl",
        )

    def _audit_fix_context(self, report: AuditReport, index: ProjectIndex) -> str:
        # File results already follow dependency order. Stable sorting preserves ties.
        severity = list(ReviewSeverity)
        findings = sorted(report.findings, key=lambda f: severity.index(f.severity), reverse=True)
        lines = ["Address the following audit findings in order using a targeted patch."]
        for finding in findings:
            lines.append(f"{finding.severity.value} {finding.file} ({finding.location}): "
                         f"{finding.issue} Recommended fix: {finding.recommendation}")
        indexed = {item.relative_path.as_posix() for item in index.files}
        for name in dict.fromkeys(f.file for f in findings):
            if name in indexed:
                lines.append(f"Current {name}:\n{self.patch_applier.editor.read_text(name)}")
        return "\n".join(lines)

    def _apply_fix(
        self, session_id: str, iterations: int, fix: FixResult, failure_key: str, escalate: bool,
        fix_attempts: list[str], patch_events: list[str], changed_files: dict[str, str],
        dependencies: DependencyChecks,
    ) -> bool:
        fix_attempts.append(fix.response.content)
        self.logger.write_event(
            session_id,
            "fix_attempted",
            {
                "iteration": iterations,
                "provider": fix.response.provider,
                "model": fix.response.model,
                "escalated": escalate,
                "failure_key": failure_key,
                "content": fix.response.content,
            },
        )
        try:
            files = self._apply_patch(session_id, fix.response.content, iterations, patch_events, dependencies)
            if files is None:
                return False
            changed_files.update(files)
            return True
        except StructuredPatchError as exc:
            patch_events.append(f"Patch rejected: {exc}")
            self.logger.write_event(
                session_id,
                "patch_rejected",
                {
                    "iteration": iterations,
                    "reason": str(exc),
                },
            )
            return False

    def _apply_patch(
        self, session_id: str, content: str, iteration: int, events: list[str], dependencies: DependencyChecks,
    ) -> dict[str, str] | None:
        try:
            patch = self.patch_applier.parse_preview_apply(content)
        except DependencyAuditError as exc:
            dependencies.rejection = f"{exc} The entire patch was withheld. Resubmit all intended edits."
            events.append(f"Patch rejected: {exc}")
            self.logger.write_event(session_id, "patch_rejected", {"iteration": iteration, "reason": str(exc)})
            return None
        dependencies.rejection = ""
        dependencies.notes.extend(note for note in patch.dependency_notes if note not in dependencies.notes)
        events.extend(patch.changes)
        self.logger.write_event(session_id, "patch_applied", patch.model_dump(mode="json"))
        return self.patch_applier.collect_changed_files(patch)

    def _finish_delivery(
        self, session_id: str, task: TaskSpec, delivery: DeliverySummary, generation: str
    ) -> list[str]:
        git_events: list[str] = []
        if delivery.status == "passed" and self.preference_memory:
            extracted = self.preference_memory.extract_and_store(
                task_summary=task.summary,
                generation=generation,
                delivery_status=delivery.status,
            )
            if extracted:
                self.logger.write_event(
                    session_id,
                    "preferences_extracted",
                    {"count": len(extracted), "keys": [p.key for p in extracted]},
                )

        if delivery.status == "passed" and self.config.tools.git_auto_commit:
            commit_results = self.git_manager.commit_all(f"Agent iteration: {task.summary[:60]}")
            git_events = [
                result.skip_reason
                if result.skipped
                else f"{' '.join(result.command)} exited {result.exit_code}"
                for result in commit_results
            ]
            self.logger.write_event(session_id, "git_commit_attempted", {"events": git_events})
        self.logger.write_event(session_id, "delivery_created", delivery.model_dump(mode="json"))
        return git_events

    def _verify(
        self, session_id: str, task: TaskSpec, changed_files: dict[str, str], iteration: int,
        dependencies: DependencyChecks,
        audit_summary: str = "",
    ) -> tuple[VerificationSummary, ReviewReport]:
        verification = self.tester.run(self.project_root)
        if dependencies.rejection:
            verification.static_analysis.append(CheckSummary(
                name="dependency audit", passed=False, skipped=False, detail=dependencies.rejection,
            ))
        analysis = self._verification_text(verification, "static_analysis")
        if audit_summary:
            analysis += f"\n\nCurrent whole-project scan:\n{audit_summary}"
        review_report = self.reviewer.run(
            task,
            changed_files=changed_files,
            test_output=self._verification_text(verification, "tests"),
            static_analysis_output=analysis,
        )
        self.logger.write_event(
            session_id,
            "verification_completed",
            {
                "iteration": iteration,
                "checks_passed": verification.passed,
                "review_passed": review_report.passed,
            },
        )
        return verification, review_report

    def _verification_text(self, verification: VerificationSummary, section: str) -> str:
        checks = verification.tests if section == "tests" else verification.static_analysis
        return "\n".join(
            f"{check.name}: passed={check.passed} skipped={check.skipped} detail={check.detail}"
            for check in checks
        )

    def _unresolved_report(
        self,
        iterations: int,
        verification: VerificationSummary,
        review_report: ReviewReport,
    ) -> str:
        failed_checks = [
            f"{check.name}: {check.detail}"
            for check in [*verification.tests, *verification.static_analysis]
            if not check.skipped and not check.passed
        ]
        findings = [
            f"{finding.severity.value} {finding.location}: {finding.issue}"
            for finding in review_report.blocking_findings
        ]
        return (
            f"Stopped after {iterations} verification iteration(s). "
            f"Failed checks: {failed_checks or ['none']}. "
            f"Blocking review findings: {findings or ['none']}."
        )
