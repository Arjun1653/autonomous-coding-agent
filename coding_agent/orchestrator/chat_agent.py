from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from coding_agent.config import AppSettings
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.project_index import ProjectIndex, ProjectIndexer
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.session_context import SessionContext
from coding_agent.tools.workspace_tools import WorkspaceToolkit, build_repo_map


@dataclass(frozen=True)
class ChatTurnResult:
    provider: str
    model: str
    content: str
    tools_used: list[str] = field(default_factory=list)


class ChatAgent:
    """Conversational assistant with repo map, persistent memory, history, and read tools."""

    def __init__(
        self,
        config: AppSettings,
        project_root: str | Path,
        router: ModelRouter | None = None,
        memory_store: ChromaStore | None = None,
        indexer: ProjectIndexer | None = None,
        session_context: SessionContext | None = None,
        max_tool_rounds: int = 8,
        max_history_messages: int = 20,
    ) -> None:
        self.config = config
        self.project_root = Path(project_root).resolve()
        self.router = router or ModelRouter(config)
        self.memory_store = memory_store
        self.indexer = indexer or ProjectIndexer(config.project_index)
        self.max_tool_rounds = max_tool_rounds
        self.max_history_messages = max_history_messages
        self.session_context = session_context or SessionContext(max_history_messages=max_history_messages)
        self.toolkit = WorkspaceToolkit(
            self.project_root,
            memory_store=self.memory_store,
            ignore_dirs=set(config.project_index.ignore_dirs) or None,
        )
        self._index: ProjectIndex | None = None

    @property
    def history(self) -> list[dict[str, Any]]:
        return self.session_context.history

    def refresh_index(self) -> ProjectIndex:
        self._index = self.indexer.build(self.project_root)
        if self.memory_store is not None:
            self.memory_store.add_project_index(self._index)
        return self._index

    def clear_history(self) -> None:
        self.session_context.clear()

    def _build_system_prompt(self, user_input: str) -> str:
        if self._index is None:
            self.refresh_index()
        repo_map = build_repo_map(
            self.project_root,
            ignore_dirs=self.toolkit.ignore_dirs,
            index=self._index,
        )

        memory_section = ""
        if self.memory_store is not None:
            records = self.memory_store.search(user_input, top_k=self.config.memory.top_k)
            if records:
                items = "\n".join(f"- [{r.metadata.get('type', 'memory')}] {r.text}" for r in records)
                memory_section = f"\n\nRelevant project memory:\n{items}"

        shared_context = self.session_context.format_for_chat()
        shared_section = f"\n\n{shared_context}" if shared_context else ""

        return (
            "You are an intelligent, concise Autonomous Coding Agent assistant.\n"
            f"You are currently opened inside the user's project directory: {self.project_root}\n\n"
            "Workspace overview:\n"
            f"{repo_map}"
            f"{memory_section}"
            f"{shared_section}\n\n"
            "Instructions:\n"
            "- You already know the project folder and path above—never ask the user where the folder is or what files are inside it.\n"
            "- When asked to explore, understand, explain, review, or find anything in the project, immediately call "
            "`list_files`, `read_file`, `search_files`, `search_memory`, or `git_status` to inspect the actual contents before answering.\n"
            "- Base all statements about files, symbols, and behavior strictly on what you observed in the workspace or tool outputs.\n"
            "- If the user wants automated multi-step code editing, test runs, and verification, you can also remind them they can run `loop <task>`."
        )

    def respond(
        self,
        user_input: str,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> ChatTurnResult:
        system_prompt = self._build_system_prompt(user_input)
        working_messages: list[dict[str, Any]] = list(self.history[-self.max_history_messages :])
        working_messages.append({"role": "user", "content": user_input})

        tools = self.toolkit.schemas()
        tools_used: list[str] = []
        last_response = None

        for _ in range(self.max_tool_rounds):
            last_response = self.router.chat(
                working_messages,
                system_prompt=system_prompt,
                tools=tools,
                prompt_hint=user_input,
            )
            if not last_response.tool_calls:
                break

            assistant_calls = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in last_response.tool_calls
            ]
            working_messages.append(
                {
                    "role": "assistant",
                    "content": last_response.content,
                    "tool_calls": assistant_calls,
                }
            )
            for tc in last_response.tool_calls:
                tools_used.append(tc.name)
                if on_tool_call is not None:
                    on_tool_call(tc.name, tc.arguments)
                output = self.toolkit.execute(tc.name, tc.arguments)
                self.session_context.record_observation(
                    tc.name,
                    tc.arguments,
                    output,
                    provider=last_response.provider,
                )
                working_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": output,
                    }
                )
        else:
            # Tool round cap reached: ask the model to synthesize a final answer without further tool calls.
            last_response = self.router.chat(
                working_messages,
                system_prompt=system_prompt,
                tools=None,
                prompt_hint=user_input,
            )

        assert last_response is not None
        final_text = last_response.content or "[empty response]"
        self.session_context.record_turn(user_input, final_text)

        return ChatTurnResult(
            provider=last_response.provider,
            model=last_response.model,
            content=final_text,
            tools_used=tools_used,
        )
