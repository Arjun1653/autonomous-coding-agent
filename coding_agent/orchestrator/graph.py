from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import unified_diff
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from pydantic import BaseModel, Field

from coding_agent.config import AppSettings
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.context_injector import ContextInjector
from coding_agent.memory.preferences import Preference, PreferenceMemory
from coding_agent.memory.project_index import ProjectIndex, ProjectIndexer
from coding_agent.nodes.auditor import AuditHistory, AuditReport, AuditorNode, FileAuditResult
from coding_agent.nodes.deliverer import DelivererNode, DeliverySummary
from coding_agent.nodes.final_reviewer import FinalReview, FinalReviewer
from coding_agent.nodes.fixer import FixerNode, FixResult
from coding_agent.nodes.generator import GeneratorNode
from coding_agent.nodes.parser import ParserNode
from coding_agent.nodes.planner import ExecutionPlan, PlanAction, PlannerNode, describe_proposal
from coding_agent.nodes.reviewer import ReviewReport, ReviewerNode, ReviewSeverity
from coding_agent.nodes.tester import CheckSummary, TesterNode, VerificationSummary
from coding_agent.orchestrator.iteration_logger import IterationLogger
from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.session_context import SessionContext
from coding_agent.orchestrator.state import OperatingMode, TaskSpec
from coding_agent.orchestrator.task_control import TaskControl, TaskInterrupted
from coding_agent.tools.docker_runner import DockerCommandRunner, DockerSandbox
from coding_agent.tools.git_manager import GitManager
from coding_agent.tools.dep_auditor import DependencyAuditError
from coding_agent.tools.structured_patch import StructuredPatchApplier, StructuredPatchError
from coding_agent.tools.model_clients import ModelResponse, OllamaClient
from coding_agent.tools.test_runner import TestRunner, is_test_path


REQUIRED_LOCAL_CLEAN_ROUNDS = 2


class LoopStatus(str):
    pass


@dataclass
class DependencyChecks:
    notes: list[str] = field(default_factory=list)
    rejection: str = ""
    patch_error: str = ""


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
    patch_diffs: list[str] = Field(default_factory=list)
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
    final_reviewer: FinalReviewer | None = None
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
    control: TaskControl | None = None
    _failure_counts: dict[str, int] = field(default_factory=dict)
    _pending: AgentLoopResult | None = field(default=None, init=False, repr=False)
    _run_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.router = self.router or ModelRouter(self.config)
        local = self.router.local_client
        self._default_tester = self.tester is None
        planning_client = local if isinstance(local, OllamaClient) else None
        self.parser = self.parser or ParserNode(self.project_root, planning_client)
        self.indexer = self.indexer or ProjectIndexer(self.config.project_index)
        self.planner = self.planner or PlannerNode(planning_client, self.router if isinstance(self.router, ModelRouter) else None)
        self.generator = self.generator or GeneratorNode(self.router)
        sandbox = DockerCommandRunner(DockerSandbox(self.project_root)) if self.config.tools.use_docker_sandbox else None
        self._sandbox_runner = sandbox
        self._verify_in_sandbox = sandbox if self.tester is None else None
        self._baseline_runner = TestRunner(sandbox) if sandbox else None
        self.tester = self.tester or TesterNode(
            run_mutation=self.config.tools.mutation_testing,
            run_coverage=self.config.tools.mutation_testing,
            runner=sandbox,
        )
        self.reviewer = self.reviewer or ReviewerNode(self.config, local)
        self.final_reviewer = self.final_reviewer or FinalReviewer(self.router.claude_client)
        self.fixer = self.fixer or FixerNode(local, local)
        self.deliverer = self.deliverer or DelivererNode()
        self.logger = self.logger or IterationLogger(self.config.app.logs_dir)
        self.patch_applier = self.patch_applier or StructuredPatchApplier(self.project_root)
        self.git_manager = self.git_manager or GitManager(self.project_root)
        self.auditor = self.auditor or AuditorNode(local, local)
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

    def run(self, user_input: str) -> AgentLoopResult:
        """Prepare a proposal. Execution starts only when its ID is approved."""
        with self._run_lock:
            self._pending = None
            session_id = uuid4().hex[:12]
            result = self._run_session(session_id, user_input, lambda: self._prepare(session_id, user_input))
            if result.status == "awaiting_approval":
                self._pending = result.model_copy(deep=True)
            return result

    def approve(self, proposal_id: str, changed_files: dict[str, str] | None = None) -> AgentLoopResult:
        with self._run_lock:
            proposal = self._pending
            if proposal is None or proposal.session_id != proposal_id:
                raise ValueError("This plan is no longer awaiting approval.")
            self._pending = None
            return self._run_session(
                proposal_id, proposal.task.raw_input,
                lambda: self._execute(proposal_id, proposal.task, proposal.plan, changed_files),
            )

    def _run_session(
        self, session_id: str, user_input: str, action: Callable[[], AgentLoopResult],
    ) -> AgentLoopResult:
        self._failure_counts.clear()
        self._patch_diffs: list[str] = []
        self._applied_files: set[str] = set()
        self._original_files: dict[str, str | None] = {}
        self._extracted_preferences: list[Preference] = []
        self._checkpoints = 0
        self._active_task: TaskSpec | None = None
        self._active_plan: ExecutionPlan | None = None
        self._active_audit: AuditReport | None = None
        self._iteration = 0
        self._started = monotonic()
        self._reproduction_note = ""
        self._last_verification = VerificationSummary()
        self._last_review = ReviewReport(passed=False, results=[])
        self._last_final_review: FinalReview | None = None
        self.logger.observer = self.control.record if self.control else None
        try:
            self._checkpoint()
            return action()
        except TaskInterrupted as exc:
            task = self._active_task or IntentParser().parse(user_input)
            return self._partial_result(session_id, task, "stopped", str(exc))
        finally:
            self.logger.observer = None

    def _checkpoint(self) -> None:
        if self.control:
            self.control.checkpoint()

    def _partial_result(self, session_id: str, task: TaskSpec, status: str, detail: str) -> AgentLoopResult:
        plan = self._active_plan or PlannerNode().run(task)
        delivery = DeliverySummary(
            task=task.raw_input, mode=task.mode.value, status=status, iterations=self._iteration,
            notes=[detail], changed_files=sorted(self._applied_files), final_review=self._last_final_review,
        )
        report = self._active_audit
        report_path = None
        if report is not None:
            report.delivery_status = status
            report.stop_reason = detail
            self._update_audit_stats(report)
            report_path = self.auditor.write_report(report, self.config.app.output_dir)
        self.logger.write_event(session_id, "task_" + status, {"summary": detail})
        return AgentLoopResult(
            session_id=session_id, task=task, plan=plan, status=status, iterations=self._iteration,
            generation=self.auditor.to_markdown(report) if report else "",
            verification=self._last_verification, review_report=self._last_review,
            delivery=delivery, patch_diffs=self._patch_diffs, unresolved_report=detail,
            audit_report=report, audit_report_path=report_path,
            log_path=self.config.app.logs_dir / f"session-{session_id}.jsonl",
        )

    def _index_for(self, task: TaskSpec) -> ProjectIndex | None:
        if task.mode == OperatingMode.GREENFIELD:
            return None
        return self.indexer.build(self.project_root)

    def _prepare(self, session_id: str, user_input: str) -> AgentLoopResult:
        task = self.parser.run(user_input).task
        self._active_task = task
        self.logger.write_event(session_id, "task_parsed", task.model_dump(mode="json"))
        self._checkpoint()
        if task.needs_clarification:
            return self._partial_result(session_id, task, "clarification", task.clarification_question or "Please clarify the task.")

        plan = self.planner.run(task, project_index=self._index_for(task))
        self._active_plan = plan
        self.logger.write_event(session_id, "plan_created", plan.model_dump(mode="json"))
        self._checkpoint()
        return self._partial_result(session_id, task, "awaiting_approval", describe_proposal(task, plan))

    def _execute(
        self, session_id: str, task: TaskSpec, plan: ExecutionPlan, changed_files: dict[str, str] | None,
    ) -> AgentLoopResult:
        self._active_task = task
        self._active_plan = plan
        self.logger.write_event(session_id, "plan_approved", {"summary": plan.summary})
        if self._verify_in_sandbox and not self._verify_in_sandbox.ensure_ready():
            return self._partial_result(
                session_id, task, "failed", "Docker sandbox image is unavailable. Verification could not start.",
            )

        initial_status = self.git_manager.status_short() if self.config.tools.git_auto_commit else None
        self._can_commit = bool(initial_status and initial_status.passed and not initial_status.stdout.strip())
        project_index = self._index_for(task)
        if project_index is not None:
            self.logger.write_event(session_id, "project_indexed", {
                "files": len(project_index.files), "languages": project_index.languages,
            })
        if task.mode == OperatingMode.FULL_AUDIT:
            return self._run_audit(session_id, task, plan, project_index, dict(changed_files or {}))

        memory_context = self.context_injector.build_context(task) if self.context_injector else ""
        if memory_context:
            self.logger.write_event(session_id, "memory_context_injected", {"length": len(memory_context)})
        if self.session_context is not None:
            loop_ctx = self.session_context.format_for_loop()
            if loop_ctx:
                memory_context = f"{memory_context}\n\n{loop_ctx}".strip() if memory_context else loop_ctx
        reproduce = any(step.action == PlanAction.REPRODUCE_BUG for step in plan.steps)
        if reproduce:
            baseline = self._reproduce_bug(session_id)
            memory_context = f"{memory_context}\n\n## Baseline test run\n{baseline}".strip()
        self._checkpoint()

        self.logger.write_event(session_id, "generation_started", {})
        generation = self.generator.run(
            plan,
            user_input=task.raw_input,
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

        effective_changed_files = dict(changed_files or {})
        fix_attempts: list[str] = []
        patch_events: list[str] = []
        dependencies = DependencyChecks()

        # Apply the generator's output as an initial patch if it is valid JSON
        try:
            self._checkpoint()
            if reproduce and self._sandbox_runner:
                self._replay_regression(session_id, generation.response.content)
            files = self._apply_patch(session_id, generation.response.content, 1, patch_events, dependencies)
            if files is not None:
                effective_changed_files.update(files)
        except (StructuredPatchError, OSError, ValueError) as exc:
            self._record_patch_error(session_id, 1, exc, patch_events, dependencies)

        clean_rounds = 0
        limit = self.config.agent.max_iterations
        for iterations in range(1, limit + 1):
            verification, review_report = self._verify(session_id, task, effective_changed_files, iterations, dependencies)
            clean = verification.passed and review_report.passed
            clean_rounds = self._record_clean_round(session_id, iterations, clean, clean_rounds)
            if clean_rounds >= REQUIRED_LOCAL_CLEAN_ROUNDS or iterations == limit:
                break
            if clean:
                continue  # Confirm the same patch in a fresh round before delivery.

            self._checkpoint()
            failure_key = self.fixer._failure_key(verification, review_report)
            self._failure_counts[failure_key] = self._failure_counts.get(failure_key, 0) + 1
            escalate = self._failure_counts[failure_key] >= self.config.agent.repeated_fix_escalation_count
            fix_kwargs = {"escalate": escalate}
            context = "\n\n".join(f"{path}:\n{content[:6000]}" for path, content in list(effective_changed_files.items())[:8])
            if context:
                fix_kwargs["audit_context"] = f"Current changed files:\n{context}"
            if fix_attempts:
                fix_kwargs["prior_attempts"] = fix_attempts[-5:]
            fix = self._format_python_patch(verification, effective_changed_files, failure_key)
            if fix is None:
                fix = self.fixer.run(task, verification, review_report, iterations, **fix_kwargs)
            if reproduce and not self._reproduction_note and self._sandbox_runner:
                try:
                    self._replay_regression(session_id, fix.response.content)
                except (ValueError, OSError):
                    pass
            patch_files = {}
            patch_applied = self._apply_fix(
                session_id, iterations, fix, failure_key, escalate, fix_attempts, patch_events, patch_files, dependencies
            )
            if patch_applied:
                effective_changed_files.update(patch_files)

        delivery = self.deliverer.run(
            task,
            iterations=iterations,
            verification=verification,
            review_report=review_report,
            changed_files=list(effective_changed_files),
        )
        progress = self._clean_round_progress(clean_rounds)
        delivery.notes.append(progress)
        if self._reproduction_note:
            delivery.notes.append(self._reproduction_note)
        if clean_rounds >= REQUIRED_LOCAL_CLEAN_ROUNDS:
            unresolved_report = self._final_review(
                session_id, task, plan, delivery, verification, review_report, effective_changed_files,
                memory_context=generation.response.content,
            )
        else:
            delivery.status = "failed"
            unresolved_report = f"{progress} {self._unresolved_report(iterations, verification, review_report)}"
            self.logger.write_event(session_id, "unresolved", {"report": unresolved_report})
        git_events = self._finish_delivery(session_id, task, delivery, verification)
        if delivery.status == "failed" and unresolved_report is None:
            unresolved_report = delivery.notes[-1]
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
            patch_diffs=self._patch_diffs,
            dependency_notes=dependencies.notes,
            git_events=git_events,
            unresolved_report=unresolved_report,
            log_path=self.config.app.logs_dir / f"session-{session_id}.jsonl",
        )

    def _reproduce_bug(self, session_id: str) -> str:
        if self._baseline_runner is None:
            summary = "Sandbox reproduction is disabled."
        else:
            self.logger.write_event(session_id, "reproduction_started", {})
            results = self._baseline_runner.run(self.project_root)
            summary = "\n".join(
                result.skip_reason or f"{' '.join(result.command)} exited {result.exit_code}\n{(result.stderr or result.stdout)[-2400:]}"
                for result in results
            )
        self.logger.write_event(session_id, "reproduction_completed", {"summary": summary})
        return summary

    def _format_python_patch(
        self, verification: VerificationSummary, changed_files: dict[str, str], failure_key: str,
    ) -> FixResult | None:
        if not self._sandbox_runner:
            return None
        failures = verification.failures
        if len(failures) != 1 or failures[0].name != "ruff check ." or "I001" not in failures[0].detail:
            return None

        operations = []
        for path, before in changed_files.items():
            if not path.endswith(".py") or path not in self._applied_files:
                continue
            self._checkpoint()
            formatted = self._sandbox_runner.run(
                ["sh", "-c", 'ruff format --stdin-filename "$1" - < "$1"', "sh", path],
                self.project_root,
            )
            after = formatted.stdout
            if not formatted.passed or after == before:
                continue
            try:
                same_program = ast.dump(ast.parse(before)) == ast.dump(ast.parse(after))
            except SyntaxError:
                continue
            if same_program:
                operations.append({"operation": "replace", "path": path, "content": after})

        if not operations:
            return None
        patch = json.dumps({"summary": "Format changed Python files with Ruff", "operations": operations})
        return FixResult(ModelResponse("ruff", "formatter", patch), failure_key)

    def _replay_regression(self, session_id: str, content: str) -> None:
        self._checkpoint()
        patch = self.patch_applier.parse(content)
        test_paths = {Path(op.path).as_posix() for op in patch.operations if is_test_path(op.path)}
        if not test_paths:
            return
        proposed = self.patch_applier.proposed_files(patch)
        files = {path: text for path, text in proposed.items() if path in test_paths}
        python_tests = sorted(path for path in files if path.endswith(".py"))
        if python_tests:
            command = ["pytest", "-q", "--", *python_tests]
        elif (self.project_root / "package.json").is_file():
            command = ["npm", "test"]
        else:
            return
        self.logger.write_event(session_id, "reproduction_started", {"files": sorted(files)})
        result = self._sandbox_runner.run_with_files(command, self.project_root, files)
        if result.skipped:
            text = result.skip_reason
        elif result.exit_code == 1:
            text = "The proposed regression test failed against the workspace before this patch."
        elif result.passed:
            text = "The proposed regression test already passed before this patch."
        else:
            text = f"The proposed regression test could not run before the patch (exit {result.exit_code})."
        self._reproduction_note = text
        self.logger.write_event(session_id, "reproduction_completed", {
            "summary": text, "detail": (result.stderr or result.stdout)[-2400:], "exit_code": result.exit_code,
        })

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
        clean_rounds = 0
        partial_files: list[FileAuditResult] = []

        def audit_progress(results: list[FileAuditResult], total: int) -> None:
            nonlocal partial_files
            partial_files = results
            self.logger.write_event(session_id, "audit_file_completed", {
                "summary": f"Scanned {len(results)} of {total} files", "file": results[-1].file,
            })

        for iteration in range(1, limit + 1):
            self._checkpoint()
            self._iteration = iteration
            if iteration > 1:
                index = self.indexer.build(self.project_root)
            analysis = self.tester.static_checks(self.project_root) if self._default_tester else None
            self._checkpoint()
            self.logger.write_event(session_id, "audit_started", {"iteration": iteration})
            if self.control and isinstance(self.auditor, AuditorNode):
                partial_files = []
                try:
                    report = self.auditor.run(index, checkpoint=self._checkpoint, on_file=audit_progress)
                except TaskInterrupted:
                    if partial_files:
                        self._active_audit = AuditReport(
                            project_root=self.project_root, files_scanned=len(partial_files), issues_found=0,
                            issues_remaining=0, file_results=partial_files, scan_complete=False,
                        )
                        history.record_scan(self._active_audit)
                    raise
            else:
                report = self.auditor.run(index)
            self._active_audit = report
            history.record_scan(report)
            self.logger.write_event(session_id, "audit_scanned", {
                "iteration": iteration, "files_scanned": report.files_scanned,
                "issues_remaining": report.issues_remaining, "clean_passes": report.clean_passes,
            })
            verification, review = self._verify(
                session_id, task, changed_files, iteration, dependencies,
                audit_summary=self.auditor.to_markdown(report), analysis=analysis,
            )
            clean = report.passed and verification.passed and review.passed
            clean_rounds = self._record_clean_round(session_id, iteration, clean, clean_rounds)
            if (clean_rounds >= REQUIRED_LOCAL_CLEAN_ROUNDS and report.clean_passes >= required) or iteration == limit:
                break
            if not report.complete:
                continue
            if clean:
                continue  # Confirm with another full scan of the same workspace.

            self._checkpoint()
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
        local_progress = self._clean_round_progress(clean_rounds)
        delivery.notes.extend([progress, local_progress])
        if report.clean_passes < required or clean_rounds < REQUIRED_LOCAL_CLEAN_ROUNDS:
            delivery.status = "failed"
        unresolved = None
        if delivery.status == "failed":
            details = [progress, local_progress, *(f"{f.file} ({f.location}): {f.issue}" for f in history.outstanding.values())]
            details.extend(f"{r.file}: {r.summary}" for r in report.results if not r.complete)
            if not report.files_scanned:
                details.append("No project files were scanned.")
            unresolved = " ".join([self._unresolved_report(iteration, verification, review), *details])
            self.logger.write_event(session_id, "unresolved", {"report": unresolved})
        else:
            audit_status = f"{report.files_scanned} files scanned. {progress} {report.issues_remaining} remaining findings."
            unresolved = self._final_review(
                session_id, task, plan, delivery, verification, review, changed_files,
                memory_context=audit_status, audit_status=audit_status,
            )
        report.delivery_status = delivery.status
        report.stop_reason = unresolved
        self._update_audit_stats(report)
        path = self.auditor.write_report(report, self.config.app.output_dir)
        self.logger.write_event(session_id, "audit_completed", {
            "files_scanned": report.files_scanned, "issues_found": report.issues_found,
            "issues_remaining": report.issues_remaining, "clean_passes": report.clean_passes,
            "report_path": str(path),
        })
        summary = self.auditor.to_markdown(report)
        git_events = self._finish_delivery(session_id, task, delivery, verification, path)
        if delivery.status == "failed" and unresolved is None:
            unresolved = delivery.notes[-1]
            report.delivery_status = delivery.status
            report.stop_reason = unresolved
            path.write_text(self.auditor.to_markdown(report), encoding="utf-8")
            summary = self.auditor.to_markdown(report)
        if self.session_context is not None:
            self.session_context.record_loop_run(
                task.summary, delivery.status, iteration, list(changed_files)
            )
        return AgentLoopResult(
            session_id=session_id, task=task, plan=plan, status=delivery.status,
            iterations=iteration, generation=summary, verification=verification,
            review_report=review, delivery=delivery, fix_attempts=fix_attempts,
            patch_events=patch_events, patch_diffs=self._patch_diffs,
            git_events=git_events, unresolved_report=unresolved,
            dependency_notes=dependencies.notes,
            audit_report=report, audit_report_path=path,
            log_path=self.config.app.logs_dir / f"session-{session_id}.jsonl",
        )

    def _update_audit_stats(self, report: AuditReport) -> None:
        report.iterations = self._iteration
        report.elapsed_seconds = monotonic() - self._started
        report.checkpoints = self._checkpoints

    @staticmethod
    def _clean_round_progress(clean_rounds: int) -> str:
        return f"Consecutive clean local rounds: {clean_rounds}/{REQUIRED_LOCAL_CLEAN_ROUNDS}."

    def _record_clean_round(self, session_id: str, iteration: int, clean: bool, previous: int) -> int:
        clean_rounds = previous + 1 if clean else 0
        self.logger.write_event(session_id, "local_clean_rounds", {
            "iteration": iteration, "clean_rounds": clean_rounds, "required": REQUIRED_LOCAL_CLEAN_ROUNDS,
            "summary": self._clean_round_progress(clean_rounds),
        })
        return clean_rounds

    def _audit_fix_context(self, report: AuditReport, index: ProjectIndex) -> str:
        # File results already follow dependency order. Stable sorting preserves ties.
        severity = list(ReviewSeverity)
        findings = sorted(report.findings, key=lambda f: severity.index(f.severity), reverse=True)[:1]
        lines = ["Address the highest-priority audit finding using a targeted patch."] if findings else []
        for finding in findings:
            lines.append(f"{finding.severity.value} {finding.file} ({finding.location}): "
                         f"{finding.issue} Recommended fix: {finding.recommendation}")
        indexed = {item.relative_path.as_posix() for item in index.files}
        for name in dict.fromkeys(f.file for f in findings):
            if name in indexed:
                lines.append(f"Current {name}:\n{self.patch_applier.editor.read_text(name)[:12000]}")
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
        except (StructuredPatchError, OSError, ValueError) as exc:
            self._record_patch_error(session_id, iterations, exc, patch_events, dependencies)
            return False

    def _record_patch_error(
        self, session_id: str, iteration: int, exc: Exception, events: list[str], dependencies: DependencyChecks,
    ) -> None:
        dependencies.patch_error = str(exc)
        events.append(f"Patch rejected: {exc}")
        self.logger.write_event(session_id, "patch_rejected", {"iteration": iteration, "reason": str(exc)})

    def _apply_patch(
        self, session_id: str, content: str, iteration: int, events: list[str], dependencies: DependencyChecks,
    ) -> dict[str, str] | None:
        self._checkpoint()
        try:
            patch = self.patch_applier.parse_preview_apply(content)
        except DependencyAuditError as exc:
            dependencies.rejection = f"{exc} The entire patch was withheld. Resubmit all intended edits."
            events.append(f"Patch rejected: {exc}")
            self.logger.write_event(session_id, "patch_rejected", {"iteration": iteration, "reason": str(exc)})
            return None
        dependencies.rejection = ""
        dependencies.patch_error = ""
        dependencies.notes.extend(note for note in patch.dependency_notes if note not in dependencies.notes)
        events.extend(patch.changes)
        self.logger.write_event(session_id, "patch_applied", patch.model_dump(mode="json"))
        self._patch_diffs.extend(preview.diff for preview in patch.previews if preview.diff)
        files = self.patch_applier.collect_changed_files(patch)
        if not files:
            dependencies.patch_error = "The patch did not change any workspace files."
            return None
        self._applied_files.update(files)
        for path in files:
            self._original_files.setdefault(path, patch.original_contents.get(path))
        if self._can_commit:
            checkpoint = self.git_manager.checkpoint(session_id, sorted(self._applied_files), iteration)
            self._checkpoints += int(checkpoint.passed)
            self.logger.write_event(session_id, "git_checkpoint", {
                "iteration": iteration, "passed": checkpoint.passed, "detail": checkpoint.stderr.strip(),
            })
        return files

    def _final_review(
        self, session_id: str, task: TaskSpec, plan: ExecutionPlan, delivery: DeliverySummary,
        verification: VerificationSummary, local_review: ReviewReport, changed_files: dict[str, str],
        *, memory_context: str, audit_status: str = "",
    ) -> str | None:
        self._checkpoint()
        if self.config.memory.enabled and self.preference_memory:
            self._extracted_preferences = self.preference_memory.extract(task.summary, memory_context)
        self._checkpoint()
        final_diff = "\n".join(
            line for path, content in changed_files.items()
            for line in unified_diff(
                (self._original_files.get(path) or "").splitlines(), content.splitlines(),
                fromfile=f"a/{path}", tofile=f"b/{path}", lineterm="",
            )
        )
        self.logger.write_event(session_id, "final_review_started", {})
        result = self.final_reviewer.run(task, plan.design, final_diff, verification, local_review, audit_status)
        self._last_final_review = result
        delivery.final_review = result
        self.logger.write_event(session_id, "final_review_completed", result.model_dump(mode="json"))
        self._checkpoint()
        if result.status == "passed":
            delivery.notes.append(f"Claude final review passed. {result.summary}")
            return None
        delivery.status = "failed"
        details = "\n".join(f"- {item.location} — {item.issue} {item.recommendation}" for item in result.findings)
        message = f"Claude final review {result.status}. {result.summary}"
        if details:
            message += f"\n{details}"
        delivery.notes.append(message)
        self.logger.write_event(session_id, "unresolved", {"report": message})
        return message

    def _finish_delivery(
        self, session_id: str, task: TaskSpec, delivery: DeliverySummary,
        verification: VerificationSummary, audit_report: Path | None = None,
    ) -> list[str]:
        git_events: list[str] = []
        if delivery.status == "passed":
            try:
                delivery.bundle_path = self.deliverer.package(
                    delivery, self.project_root, self.config.app.output_dir, session_id,
                    self._patch_diffs, verification, audit_report,
                )
            except OSError as exc:
                delivery.status = "failed"
                delivery.notes.append(f"Could not package delivery: {exc}")
        if delivery.status == "passed" and self._extracted_preferences and self.preference_memory:
            self.preference_memory.store_preferences(self._extracted_preferences)
            self.logger.write_event(session_id, "preferences_extracted", {
                "count": len(self._extracted_preferences), "keys": [p.key for p in self._extracted_preferences],
            })

        if delivery.status == "passed" and self._can_commit and self._applied_files:
            commit_results = self.git_manager.commit_files(f"Agent iteration: {task.summary[:60]}", sorted(self._applied_files))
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
        analysis: list[CheckSummary] | None = None,
    ) -> tuple[VerificationSummary, ReviewReport]:
        self._checkpoint()
        self._iteration = iteration
        self.logger.write_event(session_id, "verification_started", {"iteration": iteration})
        verification = self.tester.run(self.project_root, analysis=analysis) if analysis is not None else self.tester.run(self.project_root)
        if dependencies.rejection:
            verification.static_analysis.append(CheckSummary(
                name="dependency audit", passed=False, skipped=False, detail=dependencies.rejection,
            ))
        if dependencies.patch_error:
            verification.blockers.append(CheckSummary(
                name="implementation patch", passed=False, skipped=False, detail=dependencies.patch_error,
            ))
        self._last_verification = verification
        self._checkpoint()
        self.logger.write_event(session_id, "review_started", {"iteration": iteration})
        static_output = self._verification_text(verification, "static_analysis")
        if audit_summary:
            static_output += f"\n\nCurrent whole-project scan:\n{audit_summary}"
        review_report = self.reviewer.run(
            task,
            changed_files=changed_files,
            test_output=self._verification_text(verification, "tests"),
            static_analysis_output=static_output,
        )
        self._last_review = review_report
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
            for check in verification.failures
        ]
        findings = [
            f"{finding.severity.value} {finding.location}: {finding.issue}"
            for finding in review_report.blocking_findings
        ]
        failed_reviews = [f"{result.review_pass.value}: {result.summary}" for result in review_report.results if not result.passed]
        return (
            f"Stopped after {iterations} verification iteration(s). "
            f"Failed checks: {failed_checks or ['none']}. "
            f"Failed review passes: {failed_reviews or ['none']}. "
            f"Blocking review findings: {findings or ['none']}."
        )
