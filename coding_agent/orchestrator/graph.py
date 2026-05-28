from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from coding_agent.config import AppSettings
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.context_injector import ContextInjector
from coding_agent.memory.preferences import PreferenceMemory
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.nodes.auditor import AuditReport, AuditorNode
from coding_agent.nodes.deliverer import DelivererNode, DeliverySummary
from coding_agent.nodes.fixer import FixerNode
from coding_agent.nodes.generator import GeneratorNode
from coding_agent.nodes.parser import ParserNode
from coding_agent.nodes.planner import ExecutionPlan, PlannerNode
from coding_agent.nodes.reviewer import ReviewReport, ReviewerNode
from coding_agent.nodes.tester import TesterNode, VerificationSummary
from coding_agent.orchestrator.iteration_logger import IterationLogger
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.state import OperatingMode, TaskSpec
from coding_agent.tools.git_manager import GitManager
from coding_agent.tools.structured_patch import StructuredPatchApplier, StructuredPatchError


class LoopStatus(str):
    pass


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
        self.reviewer = self.reviewer or ReviewerNode(self.config)
        self.fixer = self.fixer or FixerNode(self.router.local_client, self.router.claude_client)
        self.deliverer = self.deliverer or DelivererNode()
        self.logger = self.logger or IterationLogger(self.config.app.logs_dir)
        self.patch_applier = self.patch_applier or StructuredPatchApplier(self.project_root)
        self.git_manager = self.git_manager or GitManager(self.project_root)
        self.auditor = self.auditor or AuditorNode(self.router.local_client, self.router.claude_client)
        if self.memory_store is None:
            self.memory_store = ChromaStore(self.config.memory)
        if self.context_injector is None:
            self.context_injector = ContextInjector(self.memory_store, top_k=self.config.memory.top_k)
        if self.preference_memory is None:
            self.preference_memory = PreferenceMemory(
                store=self.memory_store,
                extractor_client=self.router.local_client,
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

        audit_report = None
        audit_report_path = None
        if task.mode == OperatingMode.FULL_AUDIT and project_index is not None:
            audit_report = self.auditor.run(project_index)
            audit_report_path = self.auditor.write_report(audit_report, self.config.app.output_dir)
            self.logger.write_event(
                session_id,
                "audit_completed",
                {
                    "files_scanned": audit_report.files_scanned,
                    "issues_found": audit_report.issues_found,
                    "issues_remaining": audit_report.issues_remaining,
                    "report_path": str(audit_report_path),
                },
            )

        plan = self.planner.run(task, project_index=project_index)
        self.logger.write_event(session_id, "plan_created", plan.model_dump(mode="json"))

        memory_context = self.context_injector.build_context(task) if self.context_injector else ""
        if memory_context:
            self.logger.write_event(session_id, "memory_context_injected", {"length": len(memory_context)})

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
        git_events: list[str] = []

        # Apply the generator's output as an initial patch if it is valid JSON
        try:
            patch_result = self.patch_applier.parse_preview_apply(generation.response.content)
            patch_events.extend(patch_result.changes)
            effective_changed_files = self.patch_applier.collect_changed_files(patch_result)
            self.logger.write_event(
                session_id,
                "patch_applied",
                {
                    "summary": patch_result.summary,
                    "changes": patch_result.changes,
                    "previews": [p.model_dump(mode="json") for p in patch_result.previews],
                },
            )
        except StructuredPatchError:
            pass  # generator produced a plan, not a patch — fixer loop will write the code

        verification = self.tester.run(self.project_root)
        review_report = self.reviewer.run(
            task,
            changed_files=effective_changed_files,
            test_output=self._verification_text(verification, "tests"),
            static_analysis_output=self._verification_text(verification, "static_analysis"),
        )
        self.logger.write_event(
            session_id,
            "verification_completed",
            {
                "checks_passed": verification.passed,
                "review_passed": review_report.passed,
            },
        )

        iterations = 1
        while (
            (not verification.passed or not review_report.passed)
            and iterations < self.config.agent.max_iterations
        ):
            failure_key = self.fixer._failure_key(verification, review_report)
            self._failure_counts[failure_key] = self._failure_counts.get(failure_key, 0) + 1
            escalate = self._failure_counts[failure_key] >= self.config.agent.repeated_fix_escalation_count
            fix = self.fixer.run(task, verification, review_report, iterations, escalate=escalate)
            fix_attempts.append(fix.response.content)
            self.logger.write_event(
                session_id,
                "fix_attempted",
                {
                    "iteration": iterations,
                    "provider": fix.response.provider,
                    "model": fix.response.model,
                    "escalated": escalate,
                    "failure_key": fix.repeated_failure_key,
                    "content": fix.response.content,
                },
            )
            patch_applied = False
            try:
                patch_result = self.patch_applier.parse_preview_apply(fix.response.content)
                patch_applied = True
                patch_events.extend(patch_result.changes)
                effective_changed_files = self.patch_applier.collect_changed_files(patch_result)
                self.logger.write_event(
                    session_id,
                    "patch_applied",
                    {
                        "summary": patch_result.summary,
                        "changes": patch_result.changes,
                        "previews": [preview.model_dump(mode="json") for preview in patch_result.previews],
                    },
                )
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

            iterations += 1
            if not patch_applied:
                continue

            verification = self.tester.run(self.project_root)
            review_report = self.reviewer.run(
                task,
                changed_files=effective_changed_files,
                test_output=self._verification_text(verification, "tests"),
                static_analysis_output=self._verification_text(verification, "static_analysis"),
            )
            self.logger.write_event(
                session_id,
                "verification_completed",
                {
                    "iteration": iterations,
                    "checks_passed": verification.passed,
                    "review_passed": review_report.passed,
                },
            )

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
        if delivery.status == "passed" and self.preference_memory:
            extracted = self.preference_memory.extract_and_store(
                task_summary=task.summary,
                generation=generation.response.content,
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
            git_events=git_events,
            unresolved_report=unresolved_report,
            audit_report=audit_report,
            audit_report_path=audit_report_path,
            log_path=self.config.app.logs_dir / f"session-{session_id}.jsonl",
        )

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
