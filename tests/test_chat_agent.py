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


def test_router_prefers_ollama_for_most_tasks_and_claude_only_for_heavy_markers():
    config = AppSettings()
    router = ModelRouter(config)
    assert router.route_for_prompt("write a function").provider == "ollama"
    assert router.route_for_prompt("go through the life reset folder and understand everything").provider == "ollama"
    assert router.route_for_prompt("architecture").provider == "claude"
    assert router.route_for_prompt("security review").provider == "claude"


def test_reviewer_and_agent_loop_respect_ollama_only_route(tmp_path, monkeypatch):
    from coding_agent.nodes.reviewer import ReviewerNode
    from coding_agent.orchestrator.graph import AgentLoop
    from coding_agent.orchestrator.intent_parser import IntentParser

    monkeypatch.setitem(sys.modules, "chromadb", None)

    class FailIfCalledClaude:
        provider = "claude"

        def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
            raise AssertionError("Claude should not be called when generation_route is ollama")

        def health_check(self) -> HealthCheck:
            return HealthCheck(self.provider, True, "ok")

    class LocalReviewerFake:
        provider = "ollama"

        def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
            return ModelResponse(self.provider, "qwen", '{"passed": true, "summary": "ok", "findings": []}')

        def health_check(self) -> HealthCheck:
            return HealthCheck(self.provider, True, "ok")

    cfg = AppSettings(memory=MemoryConfig(persist_dir=tmp_path / ".chroma"))
    cfg.agent.generation_route = "ollama"

    report = ReviewerNode(cfg, local_client=LocalReviewerFake(), claude_client=FailIfCalledClaude()).run(
        IntentParser().parse("add helper"),
        changed_files={"helper.py": "def f(): return 1\n"},
    )
    assert report.passed is True
    assert all(r.model_provider == "ollama" for r in report.results)

    loop = AgentLoop(config=cfg, project_root=tmp_path)
    assert loop.fixer.escalation_client is loop.router.local_client
    assert loop.auditor.cross_file_client is loop.router.local_client


def test_router_chat_falls_back_to_local_when_claude_unavailable():
    class MissingClaude:
        provider = "claude"
        calls = 0

        def chat(self, messages, system_prompt=None, tools=None):
            self.calls += 1
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    class LocalFake:
        provider = "ollama"

        def chat(self, messages, system_prompt=None, tools=None):
            return ChatResponse(provider="ollama", model="qwen2.5-coder:7b", content="local fallback")

    cloud = MissingClaude()
    router = ModelRouter(AppSettings(), local_client=LocalFake(), claude_client=cloud)
    res = router.chat([{"role": "user", "content": "explain this project's architecture"}])
    assert cloud.calls == 1
    assert res.provider == "ollama"
    assert res.content == "local fallback"


def test_ollama_chat_retries_tool_request_with_keep_alive(requests_mock, caplog):
    config = AppSettings().models
    config.ollama_keep_alive = "10m"
    client = OllamaClient(config)
    caplog.set_level("DEBUG", logger="coding_agent.tools.model_clients")
    requests_mock.post(
        "http://localhost:11434/api/chat",
        [
            {"status_code": 400},
            {
                "json": {
                    "message": {
                        "role": "assistant",
                        "content": '{"name": "list_files", "arguments": {"path": "."}}',
                    },
                    "prompt_eval_duration": 1_500_000,
                }
            },
        ],
    )
    res = client.chat(
        [{"role": "user", "content": "list files"}],
        tools=[{"name": "list_files", "description": "list", "parameters": {"type": "object", "properties": {}}}],
    )
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "list_files"
    assert res.tool_calls[0].arguments == {"path": "."}
    initial, retry = (request.json() for request in requests_mock.request_history)
    assert "tools" in initial
    assert "tools" not in retry
    assert initial["keep_alive"] == retry["keep_alive"] == "10m"
    assert "cache_control" not in initial
    assert "prompt_eval_duration_ns=1500000" in caplog.text


@pytest.mark.parametrize("keep_alive", [None, "10m", 0])
def test_ollama_generate_reports_cached_tokens(keep_alive, requests_mock, caplog):
    config = AppSettings().models
    config.ollama_keep_alive = keep_alive
    client = OllamaClient(config)
    caplog.set_level("DEBUG", logger="coding_agent.tools.model_clients")
    requests_mock.post(
        "http://localhost:11434/api/generate",
        json={"response": " fresh response ", "prompt_eval_cached_count": 64},
    )

    result = client.generate("User prompt", system_prompt="System prompt")

    assert result.content == "fresh response"
    sent = requests_mock.last_request.json()
    assert sent["prompt"] == "System prompt\n\nUser request:\nUser prompt"
    if keep_alive is None:
        assert "keep_alive" not in sent
    else:
        assert sent["keep_alive"] == keep_alive
    assert "prompt_eval_cached_count=64" in caplog.text


def test_ollama_generation_sends_a_schema_for_structured_work(requests_mock):
    from coding_agent.tools.structured_patch import StructuredPatchPayload

    config = AppSettings()
    config.agent.generation_route = "ollama"
    requests_mock.post("http://localhost:11434/api/generate", json={"response": "{}"})
    schema = StructuredPatchPayload.model_json_schema()

    ModelRouter(config).generate("Generate a patch", schema=schema)

    request = requests_mock.last_request.json()
    assert request["format"] == schema
    assert request["options"]["temperature"] == 0


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_claude_generate_configures_prompt_cache(cache_enabled, requests_mock, monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    config = AppSettings().models
    config.claude_prompt_caching = cache_enabled
    client = ClaudeClient(config)
    caplog.set_level("DEBUG", logger="coding_agent.tools.model_clients")
    requests_mock.post(
        "https://api.anthropic.com/v1/messages",
        json={
            "content": [{"type": "text", "text": " fresh response "}],
            "usage": {"cache_read_input_tokens": 1024, "cache_creation_input_tokens": 150},
        },
    )

    result = client.generate("User prompt", system_prompt="System prompt")

    assert result.content == "fresh response"
    sent = requests_mock.last_request.json()
    assert sent["system"] == "System prompt"
    assert sent["messages"] == [{"role": "user", "content": "User prompt"}]
    if cache_enabled:
        assert sent["cache_control"] == {"type": "ephemeral"}
        assert "cache_read_input_tokens=1024 cache_creation_input_tokens=150" in caplog.text
    else:
        assert "cache_control" not in sent
        assert "Claude prompt cache" not in caplog.text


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
    assert sent["cache_control"] == {"type": "ephemeral"}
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


def test_ollama_and_claude_share_tool_observations_on_model_switch(tmp_path, monkeypatch):
    from coding_agent.orchestrator.session_context import SessionContext

    monkeypatch.setitem(sys.modules, "chromadb", None)
    (tmp_path / "auth.py").write_text("SECRET = 'changeme'\n", encoding="utf-8")

    class OllamaFake:
        provider = "ollama"

        def __init__(self) -> None:
            self.step = 0

        def health_check(self) -> HealthCheck:
            return HealthCheck(self.provider, True, "ok")

        def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
            return ModelResponse(self.provider, "qwen", "ok")

        def chat(self, messages, system_prompt=None, tools=None) -> ChatResponse:
            self.step += 1
            if self.step == 1:
                return ChatResponse(
                    provider="ollama",
                    model="qwen2.5-coder:7b",
                    content="",
                    tool_calls=[ToolCall(id="o_1", name="read_file", arguments={"path": "auth.py"})],
                )
            return ChatResponse(provider="ollama", model="qwen2.5-coder:7b", content="Auth uses SECRET.")

    class ClaudeFake:
        provider = "claude"

        def __init__(self) -> None:
            self.seen_system_prompts: list[str] = []
            self.seen_messages: list[list[dict]] = []

        def health_check(self) -> HealthCheck:
            return HealthCheck(self.provider, True, "ok")

        def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
            return ModelResponse(self.provider, "claude-sonnet-4-6", "ok")

        def chat(self, messages, system_prompt=None, tools=None) -> ChatResponse:
            self.seen_system_prompts.append(system_prompt or "")
            self.seen_messages.append(messages)
            return ChatResponse(provider="claude", model="claude-sonnet-4-6", content="Hardcoded secret found.")

    cfg = AppSettings(memory=MemoryConfig(persist_dir=tmp_path / ".chroma"))
    store = ChromaStore(cfg.memory, tmp_path)
    claude = ClaudeFake()
    router = ModelRouter(cfg, local_client=OllamaFake(), claude_client=claude)
    shared = SessionContext()
    agent = ChatAgent(config=cfg, project_root=tmp_path, router=router, memory_store=store, session_context=shared)

    t1 = agent.respond("check auth.py")
    assert t1.provider == "ollama"

    # Switch to Claude via security prompt — Claude should see Ollama's turn AND read_file observation.
    t2 = agent.respond("run a security review on what we just found")
    assert t2.provider == "claude"
    assert "SECRET = 'changeme'" in claude.seen_system_prompts[0]
    assert "via ollama" in claude.seen_system_prompts[0]
    assert any(m["role"] == "assistant" and "Auth uses SECRET." in m["content"] for m in claude.seen_messages[0])


def test_chat_and_agent_loop_share_session_context_and_escalation_history(tmp_path, monkeypatch):
    from coding_agent.config import AgentConfig, AppConfig
    from coding_agent.nodes.reviewer import ReviewReport
    from coding_agent.nodes.tester import CheckSummary, VerificationSummary
    from coding_agent.orchestrator.graph import AgentLoop
    from coding_agent.orchestrator.session_context import SessionContext

    monkeypatch.setitem(sys.modules, "chromadb", None)
    shared = SessionContext()
    shared.record_turn("inspect app.py", "app.py returns 1")
    shared.record_observation("read_file", {"path": "app.py"}, "1: def f(): return 1", provider="ollama")

    class RecordingClient:
        def __init__(self, provider: str, content: str) -> None:
            self.provider = provider
            self.model = f"{provider}-model"
            self.content = content
            self.prompts: list[str] = []

        def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
            self.prompts.append(prompt)
            return ModelResponse(self.provider, self.model, self.content)

        def health_check(self) -> HealthCheck:
            return HealthCheck(self.provider, True, "ok")

    class FailingTester:
        def run(self, project_root):
            return VerificationSummary(
                tests=[CheckSummary(name="tests", passed=False, skipped=False, detail="boom")],
                static_analysis=[],
            )

    class PassingReviewer:
        def run(self, task, changed_files, test_output="", static_analysis_output=""):
            return ReviewReport(passed=True, results=[])

    cfg = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs"),
        agent=AgentConfig(max_iterations=3, repeated_fix_escalation_count=2),
        memory=MemoryConfig(persist_dir=tmp_path / ".chroma"),
    )
    local = RecordingClient("ollama", "bad patch from ollama")
    claude = RecordingClient("claude", "escalated patch from claude")
    router = ModelRouter(cfg, local_client=local, claude_client=claude)
    loop = AgentLoop(
        config=cfg,
        project_root=tmp_path,
        router=router,
        tester=FailingTester(),
        reviewer=PassingReviewer(),
        session_context=shared,
    )

    result = loop.run("fix app.py")
    assert result.status == "failed"
    # Generator saw prior chat context and inspected file excerpt
    assert "app.py returns 1" in local.prompts[0]
    assert "def f(): return 1" in local.prompts[0]
    # Escalated Fixer call on Claude saw Ollama's prior failed attempt
    assert len(claude.prompts) == 1
    assert "bad patch from ollama" in claude.prompts[0]
    # SessionContext recorded the loop outcome for subsequent ChatAgent turns
    assert shared.loop_runs and "fix app.py" in shared.format_for_chat()
