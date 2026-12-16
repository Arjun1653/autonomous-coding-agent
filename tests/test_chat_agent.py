from __future__ import annotations

from pathlib import Path
import sys

import pytest

from coding_agent.config import AppSettings, MemoryConfig, ProjectIndexConfig
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.orchestrator.chat_agent import ChatAgent
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.tools.model_clients import (
    ChatResponse,
    ClaudeClient,
    HealthCheck,
    ModelResponse,
    OllamaClient,
    ToolCall,
)
from coding_agent.tools.workspace_tools import WorkspaceToolkit, build_repo_map


def test_workspace_toolkit_blocks_path_traversal(tmp_path):
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "README.md").write_text("# Hello\nWorld\n", encoding="utf-8")

    toolkit = WorkspaceToolkit(project)
    assert "README.md" in toolkit.list_files()
    assert "1: # Hello" in toolkit.read_file("README.md")

    err = toolkit.execute("read_file", {"path": "../secret.txt"})
    assert "outside project root" in err

    search_out = toolkit.search_files("World")
    assert "README.md:2: World" in search_out


def test_project_indexer_extracts_preview_and_extensionless_files(tmp_path):
    (tmp_path / "README").write_text("Project overview line\nSecond line\n", encoding="utf-8")
    (tmp_path / "index.html").write_text("<h1>Life Reset</h1>", encoding="utf-8")

    index = ProjectIndexer(
        ProjectIndexConfig(include_extensions=[".html"], ignore_dirs=[".git"], max_file_bytes=50_000)
    ).build(tmp_path)

    rels = {f.relative_path.as_posix(): f for f in index.files}
    assert "README" in rels
    assert "index.html" in rels
    assert "Project overview line" in rels["README"].preview
    assert "Life Reset" in rels["index.html"].preview


def test_router_routes_exploration_to_claude_and_simple_to_ollama():
    config = AppSettings()
    router = ModelRouter(config)
    assert router.route_for_prompt("write a function").provider == "ollama"
    assert router.route_for_prompt("architecture").provider == "claude"
    assert router.route_for_prompt("go through the life reset folder and understand everything").provider == "claude"


def test_router_chat_falls_back_to_local_when_claude_unavailable():
    class MissingClaude:
        provider = "claude"

        def chat(self, messages, system_prompt=None, tools=None):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    class LocalFake:
        provider = "ollama"

        def chat(self, messages, system_prompt=None, tools=None):
            return ChatResponse(provider="ollama", model="qwen2.5-coder:7b", content="local fallback")

    router = ModelRouter(AppSettings(), local_client=LocalFake(), claude_client=MissingClaude())
    res = router.chat([{"role": "user", "content": "explain this project"}])
    assert res.provider == "ollama"
    assert res.content == "local fallback"


def test_ollama_chat_parses_json_tool_call_in_content(requests_mock):
    config = AppSettings().models
    client = OllamaClient(config)
    requests_mock.post(
        "http://localhost:11434/api/chat",
        json={
            "message": {
                "role": "assistant",
                "content": '{"name": "list_files", "arguments": {"path": "."}}',
            }
        },
    )
    res = client.chat(
        [{"role": "user", "content": "list files"}],
        tools=[{"name": "list_files", "description": "list", "parameters": {"type": "object", "properties": {}}}],
    )
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "list_files"
    assert res.tool_calls[0].arguments == {"path": "."}


def test_claude_chat_handles_tool_use_and_tool_result(requests_mock, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = ClaudeClient(AppSettings().models)
    requests_mock.post(
        "https://api.anthropic.com/v1/messages",
        json={
            "content": [
                {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "app.py"}},
            ]
        },
    )
    res = client.chat(
        [
            {"role": "user", "content": "read app.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "tu_0", "name": "list_files", "arguments": {}}]},
            {"role": "tool", "tool_call_id": "tu_0", "name": "list_files", "content": "app.py"},
        ],
        system_prompt="sys",
        tools=[{"name": "read_file", "description": "read", "parameters": {"type": "object", "properties": {}}}],
    )
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].id == "tu_1"
    assert res.tool_calls[0].name == "read_file"
    sent = requests_mock.last_request.json()
    assert sent["max_tokens"] == 4096
    assert sent["messages"][2]["content"][0]["type"] == "tool_result"


def test_chat_agent_executes_tools_and_keeps_history(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    (tmp_path / "notes.md").write_text("# Life Reset\nGoal: Build daily habits.\n", encoding="utf-8")

    class ScriptedClaude:
        provider = "claude"

        def __init__(self) -> None:
            self.calls: list[list[dict]] = []

        def health_check(self) -> HealthCheck:
            return HealthCheck(self.provider, True, "ok")

        def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
            return ModelResponse(self.provider, "claude-sonnet-4-6", "unused")

        def chat(self, messages, system_prompt=None, tools=None) -> ChatResponse:
            self.calls.append(messages)
            if len(self.calls) == 1:
                assert str(tmp_path.resolve()) in (system_prompt or "")
                return ChatResponse(
                    provider="claude",
                    model="claude-sonnet-4-6",
                    content="",
                    tool_calls=[ToolCall(id="tc_1", name="read_file", arguments={"path": "notes.md"})],
                )
            if len(self.calls) == 2:
                tool_msg = messages[-1]
                assert tool_msg["role"] == "tool"
                assert "Build daily habits." in tool_msg["content"]
                return ChatResponse(
                    provider="claude",
                    model="claude-sonnet-4-6",
                    content="This folder contains notes.md about building daily habits.",
                )
            assert any(m["role"] == "assistant" and "daily habits" in m["content"] for m in messages)
            return ChatResponse(
                provider="claude",
                model="claude-sonnet-4-6",
                content="Follow-up answered using history.",
            )

    config = AppSettings(memory=MemoryConfig(persist_dir=tmp_path / ".chroma"))
    store = ChromaStore(config.memory, tmp_path)
    claude = ScriptedClaude()
    router = ModelRouter(config, local_client=claude, claude_client=claude)
    agent = ChatAgent(config=config, project_root=tmp_path, router=router, memory_store=store)

    seen_tools: list[str] = []
    turn1 = agent.respond(
        "go through this folder and understand everything",
        on_tool_call=lambda name, _args: seen_tools.append(name),
    )
    assert seen_tools == ["read_file"]
    assert "daily habits" in turn1.content

    turn2 = agent.respond("summarize our previous answer")
    assert turn2.content == "Follow-up answered using history."
    assert len(agent.history) == 4


def test_build_repo_map_handles_project_directory(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    index = ProjectIndexer(ProjectIndexConfig()).build(tmp_path)
    repo_map = build_repo_map(tmp_path, index=index)
    assert tmp_path.name in repo_map
    assert "src/main.py" in repo_map
