from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from coding_agent.config import AppSettings
from coding_agent.memory.decision_log import DecisionLog
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.nodes.planner import PlannerNode
from coding_agent.nodes.reviewer import ReviewerNode
from coding_agent.nodes.tester import TesterNode
from coding_agent.orchestrator.chat_agent import ChatAgent
from coding_agent.orchestrator.graph import AgentLoop
from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.session_context import SessionContext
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
        self.reviewer = ReviewerNode(config)
        self.docker = DockerSandbox(self.project_root)
        self.chat_agent = ChatAgent(
            config=config,
            project_root=self.project_root,
            router=self.router,
            memory_store=self.memory_store,
            indexer=self.project_indexer,
            session_context=self.session_context,
        )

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
            "Commands: [bold]health[/bold] · [bold]route <auto|ollama|claude>[/bold] · "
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
                self.console.print("\nGoodbye.")
                return

            if not user_input:
                continue

            lower = user_input.lower()

            if lower in {"exit", "quit"}:
                self.console.print("Goodbye.")
                return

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
                mode = lower[5:].strip()
                if not mode:
                    self.console.print(f"Current generation route: [bold]{self.config.agent.generation_route}[/bold]")
                elif mode in {"auto", "ollama", "claude"}:
                    self.config.agent.generation_route = mode  # type: ignore[assignment]
                    self.console.print(f"[green]Generation route set to: {mode}[/green]")
                else:
                    self.console.print("[yellow]Usage: route <auto|ollama|claude>[/yellow]")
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

            if lower.startswith("loop "):
                result = self.loop.run(user_input[5:])
                self.console.print(result.model_dump(mode="json"))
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
