from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from coding_agent.config import AppSettings
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.context_injector import ContextInjector
from coding_agent.memory.decision_log import DecisionLog
from coding_agent.memory.preferences import PreferenceMemory
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.nodes.planner import PlannerNode
from coding_agent.nodes.reviewer import ReviewerNode
from coding_agent.nodes.tester import TesterNode
from coding_agent.orchestrator.graph import AgentLoop
from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.tools.docker_runner import DockerSandbox


class TerminalUI:
    def __init__(self, config: AppSettings, project_root: str | Path = ".") -> None:
        self.config = config
        self.project_root = Path(project_root).resolve()
        self.console = Console()
        self.router = ModelRouter(config)
        self.intent_parser = IntentParser()
        self.project_indexer = ProjectIndexer(config.project_index)
        self.memory_store = ChromaStore(config.memory)
        self.context_injector = ContextInjector(self.memory_store, top_k=config.memory.top_k)
        self.decision_log = DecisionLog(self.memory_store)
        self.preference_memory = PreferenceMemory(
            store=self.memory_store,
            extractor_client=self.router.local_client,
        )
        self.planner = PlannerNode()
        self.tester = TesterNode(
            run_mutation=config.tools.mutation_testing,
            run_coverage=config.tools.mutation_testing,
        )
        self.reviewer = ReviewerNode(config)
        self.docker = DockerSandbox(self.project_root)
        self.loop = AgentLoop(
            config=config,
            project_root=self.project_root,
            router=self.router,
            memory_store=self.memory_store,
            context_injector=self.context_injector,
            preference_memory=self.preference_memory,
        )

    def run(self) -> None:
        self.console.print(Panel.fit(
            self.config.app.name,
            subtitle=f"project: {self.project_root.name}  •  v0.1.0",
        ))
        self._print_health_checks()
        self.console.print(
            "Commands: [bold]health[/bold] · [bold]parse <text>[/bold] · [bold]plan <text>[/bold] · "
            "[bold]index[/bold] · [bold]checks[/bold] · [bold]review <text>[/bold] · "
            "[bold]loop <text>[/bold] · [bold]memory search <query>[/bold] · "
            "[bold]reject <approach> | <reason>[/bold] · [bold]decide <decision> | <rationale>[/bold] · "
            "[bold]docker[/bold] · [bold]exit[/bold]"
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
                index = self.project_indexer.build(self.project_root)
                self.memory_store.add_project_index(index)
                backend = "ChromaDB" if self.memory_store.using_chroma else "in-memory"
                self.console.print(
                    f"Indexed {len(index.files)} files. "
                    f"Languages: {index.languages}. Memory: {backend}"
                )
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

            # Default: route to model
            try:
                response = self.router.generate(
                    user_input,
                    system_prompt="You are a concise autonomous coding agent assistant.",
                )
                self.console.print(
                    f"[bold green]Agent ({response.provider}:{response.model})> [/bold green]"
                    f"{response.content or '[empty response]'}"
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
