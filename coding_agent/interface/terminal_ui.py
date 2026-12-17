from __future__ import annotations

from pathlib import Path
from threading import Thread

from rich.console import Console
from rich.panel import Panel

from coding_agent.config import AppSettings
from coding_agent.memory.decision_log import DecisionLog
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.nodes.planner import PlannerNode, revise_proposal
from coding_agent.nodes.tester import TesterNode
from coding_agent.orchestrator.chat_agent import ChatAgent
from coding_agent.orchestrator.graph import AgentLoop, AgentLoopResult
from coding_agent.orchestrator.intent_parser import IntentParser, is_task_request
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.session_context import SessionContext
from coding_agent.orchestrator.task_control import TaskControl, task_instruction
from coding_agent.tools.docker_runner import DockerSandbox


class TerminalUI:
    def __init__(self, config: AppSettings, project_root: str | Path = ".") -> None:
        self.config = config
        self.project_root = Path(project_root).resolve()
        self.console = Console()
        self.router = ModelRouter(config)
        self.intent_parser = IntentParser()
        self.project_indexer = ProjectIndexer(config.project_index)
        self.session_context = SessionContext()
        self.loop = AgentLoop(
            config=config,
            project_root=self.project_root,
            router=self.router,
            session_context=self.session_context,
        )
        self.memory_store = self.loop.memory_store
        self.context_injector = self.loop.context_injector
        self.preference_memory = self.loop.preference_memory
        self.decision_log = DecisionLog(self.memory_store, project=self.memory_store.project)
        self.planner = PlannerNode()
        self.tester = TesterNode(
            run_mutation=config.tools.mutation_testing,
            run_coverage=config.tools.mutation_testing,
        )
        self.reviewer = self.loop.reviewer
        self.docker = DockerSandbox(self.project_root)
        self.chat_agent = ChatAgent(
            config=config,
            project_root=self.project_root,
            router=self.router,
            memory_store=self.memory_store,
            indexer=self.project_indexer,
            session_context=self.session_context,
        )
        self._worker: Thread | None = None
        self._control: TaskControl | None = None
        self._last_result = None
        self._last_audit_report: Path | None = None
        self._clarification: str | None = None
        self._proposal: AgentLoopResult | None = None

    def run(self) -> None:
        self.console.print(Panel.fit(
            self.config.app.name,
            subtitle=f"project: {self.project_root.name}  •  v0.1.0",
        ))
        self._print_health_checks()
        if self.project_root.is_dir():
            index = self.chat_agent.refresh_index()
            self.console.print(
                f"[dim]Indexed {len(index.files)} files in {self.project_root.name}.[/dim]"
            )
        self.console.print(
            "Commands: [bold]health[/bold] · [bold]approve[/bold] · [bold]stop[/bold] · "
            "[bold]parse <text>[/bold] · [bold]plan <text>[/bold] · "
            "[bold]index[/bold] · [bold]checks[/bold] · [bold]review <text>[/bold] · "
            "[bold]loop <text>[/bold] · [bold]memory search <query>[/bold] · "
            "[bold]reject <approach> | <reason>[/bold] · [bold]decide <decision> | <rationale>[/bold] · "
            "[bold]docker[/bold] · [bold]clear[/bold] · [bold]exit[/bold]"
        )

        while True:
            try:
                user_input = self.console.input("[bold cyan]You> [/bold cyan]").strip()
            except (EOFError, KeyboardInterrupt):
                self._stop_task()
                self.console.print("\nGoodbye.")
                return

            if not user_input:
                continue

            lower = user_input.lower()

            if lower in {"exit", "quit"}:
                self._stop_task()
                self.console.print("Goodbye.")
                return

            action, detail = task_instruction(user_input)
            if self._worker and (self._proposal or self._clarification):
                self._worker.join()
            if action == "skip_performance":
                self.config.agent.skip_performance_review = True
                self.console.print("Performance review will be skipped on subsequent review passes this session.")
                continue

            if self._worker and self._worker.is_alive():
                if action in {"stop", "redirect"}:
                    self._control.request_stop()
                    self.console.print("Stopping at the next safe step.")
                    if action == "redirect" and detail:
                        self._start_task(detail, previous=self._worker)
                elif action == "status" or is_task_request(user_input):
                    self.console.print(self._control.status(), markup=False)
                else:
                    try:
                        response = self.router.local_client.generate(
                            f"Progress: {self._control.status()}\nQuestion: {user_input}",
                            system_prompt="Answer briefly using only the supplied task progress.",
                        )
                        self.console.print(response.content, markup=False)
                    except Exception:
                        self.console.print(self._control.status(), markup=False)
                continue

            if lower in {"roll back the last change", "rollback", "revert the last agent commit"}:
                self.console.print(self.loop.git_manager.revert_last_agent_commit(), markup=False)
                continue

            if action == "stop":
                self._clarification = None
                message = "Plan cancelled." if self._proposal else "There is no running task."
                self._proposal = None
                self.console.print(message)
                continue

            if action == "approve":
                if self._proposal is None:
                    self.console.print("There is no plan awaiting approval.")
                else:
                    proposal, self._proposal = self._proposal, None
                    self._start_task(proposal.task.raw_input, approval_id=proposal.session_id)
                continue

            if self._proposal is not None:
                if action == "status":
                    self.console.print(self._proposal.unresolved_report, markup=False)
                else:
                    proposal, self._proposal = self._proposal, None
                    revised = detail if action == "redirect" else revise_proposal(proposal.task, proposal.plan, user_input)
                    self._start_task(revised)
                continue

            if lower == "show me the audit report":
                if self._last_audit_report and self._last_audit_report.is_file():
                    self.console.print(self._last_audit_report.read_text(encoding="utf-8"), markup=False)
                else:
                    self.console.print("No audit report is available in this session.")
                continue

            if lower in {"what files did you touch?", "what did you change?"} and self._last_result:
                result = self._last_result
                self.console.print("\n".join(result.patch_diffs or result.delivery.changed_files) or "No file changes.", markup=False)
                continue

            if self._clarification is not None:
                request, self._clarification = self._clarification, None
                self._start_task(f"{request}\n\nUser clarification: {user_input}")
                continue

            if lower == "health":
                self._print_health_checks()
                continue

            if lower == "docker":
                self._print_docker_status()
                continue

            if lower.startswith("parse "):
                task = self.intent_parser.parse(user_input[6:])
                self.console.print(task.model_dump(mode="json"))
                continue

            if lower.startswith("plan "):
                task = self.intent_parser.parse(user_input[5:])
                plan = self.planner.run(task)
                self.console.print(plan.model_dump(mode="json"))
                continue

            if lower == "index":
                index = self.chat_agent.refresh_index()
                backend = "ChromaDB" if self.memory_store.using_chroma else "in-memory"
                self.console.print(
                    f"Indexed {len(index.files)} files. "
                    f"Languages: {index.languages}. Memory: {backend}"
                )
                continue

            if lower == "clear":
                self.chat_agent.clear_history()
                self.console.print("[dim]Conversation history cleared.[/dim]")
                continue

            if lower == "route" or lower.startswith("route "):
                self.console.print("Ollama handles local work. Claude reviews locally verified work once before delivery.")
                continue

            if lower == "checks":
                summary = self.tester.run(self.project_root)
                self.console.print(summary.model_dump(mode="json"))
                continue

            if lower.startswith("review "):
                task = self.intent_parser.parse(user_input[7:])
                report = self.reviewer.run(task, changed_files={})
                self.console.print(report.model_dump(mode="json"))
                continue

            if lower.startswith("loop ") or is_task_request(user_input):
                self._start_task(user_input[5:] if lower.startswith("loop ") else user_input)
                continue

            if lower.startswith("memory search "):
                query = user_input[14:]
                records = self.memory_store.search(query, top_k=self.config.memory.top_k)
                if records:
                    for rec in records:
                        self.console.print(f"[dim][{rec.metadata.get('type', '?')}][/dim] {rec.text}")
                else:
                    self.console.print("[dim]No matching memory records.[/dim]")
                continue

            if lower.startswith("reject "):
                parts = user_input[7:].split("|", 1)
                if len(parts) == 2:
                    self.preference_memory.store_rejection(parts[0].strip(), parts[1].strip())
                    self.console.print("[green]Rejection stored.[/green]")
                else:
                    self.console.print("[yellow]Usage: reject <approach> | <reason>[/yellow]")
                continue

            if lower.startswith("decide "):
                parts = user_input[7:].split("|", 1)
                if len(parts) == 2:
                    self.decision_log.record(parts[0].strip(), parts[1].strip())
                    self.console.print("[green]Decision logged.[/green]")
                else:
                    self.console.print("[yellow]Usage: decide <decision> | <rationale>[/yellow]")
                continue

            # Default: route to context-aware, tool-enabled ChatAgent
            try:
                def _on_tool(tool_name: str, tool_args: dict) -> None:
                    args_str = ", ".join(f"{k}={v!r}" for k, v in tool_args.items())
                    self.console.print(f"[dim]  -> {tool_name}({args_str})[/dim]")

                result = self.chat_agent.respond(user_input, on_tool_call=_on_tool)
                self.console.print(
                    f"[bold green]Agent ({result.provider}:{result.model})> [/bold green]"
                    f"{result.content or '[empty response]'}"
                )
            except Exception as exc:
                self.console.print(f"[bold red]Agent error> [/bold red]{exc}")

    def _start_task(self, query: str, previous: Thread | None = None, approval_id: str | None = None) -> None:
        from coding_agent.interface.web_ui import _event_to_message

        def progress(event: str, payload: dict) -> None:
            message = _event_to_message(event, payload)
            if message:
                self.console.print(message, markup=False)

        control = TaskControl(progress)
        self._control = control

        def work() -> None:
            if previous is not None:
                previous.join()
            try:
                self.loop.control = control
                result = self.loop.approve(approval_id) if approval_id else self.loop.run(query)
                if result.audit_report_path:
                    self._last_audit_report = result.audit_report_path
                if result.status == "awaiting_approval":
                    self._proposal = result
                    self.console.print(result.unresolved_report, markup=False)
                elif result.status == "clarification":
                    self._clarification = query
                    self.console.print(result.unresolved_report, markup=False)
                else:
                    self._last_result = result
                    self.console.print(result.model_dump(mode="json"))
            except Exception as exc:
                self.console.print(f"Agent error: {exc}", markup=False)

        self._worker = Thread(target=work, daemon=True)
        self._worker.start()

    def _stop_task(self) -> None:
        if self._worker and self._worker.is_alive():
            self._control.request_stop()
            self._worker.join()

    def _print_health_checks(self) -> None:
        for check in self.router.health_checks():
            style = "green" if check.available else "yellow"
            status = "available" if check.available else "unavailable"
            self.console.print(f"[{style}]{check.provider}: {status} - {check.detail}[/{style}]")

    def _print_docker_status(self) -> None:
        if self.docker.available:
            self.console.print("[green]Docker: available[/green]")
            built = self.docker.ensure_image()
            status = "image ready" if built else "image not built (run docker build)"
            self.console.print(f"[green]Sandbox image: {status}[/green]")
        else:
            self.console.print(
                "[yellow]Docker: unavailable — install Docker Desktop to enable sandboxed execution[/yellow]"
            )
