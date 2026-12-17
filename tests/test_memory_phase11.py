from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from coding_agent.config import AppConfig, AppSettings, MemoryConfig
from coding_agent.memory.chroma_store import ChromaStore, MemoryRecord
from coding_agent.memory.context_injector import ContextInjector
from coding_agent.memory.decision_log import DecisionLog
from coding_agent.memory.preferences import PreferenceMemory
from coding_agent.orchestrator.graph import AgentLoop
from coding_agent.orchestrator.state import OperatingMode, TaskSpec
from coding_agent.tools.model_clients import HealthCheck, ModelResponse


# ---------- fakes ----------

class FakeExtractorClient:
    """Returns a preferences JSON payload."""
    provider = "fake"
    model = "fake-model"

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        return ModelResponse(
            provider=self.provider,
            model=self.model,
            content='{"preferences": [{"key": "language", "value": "Python"}, {"key": "style", "value": "snake_case"}]}',
        )

    def health_check(self) -> HealthCheck:
        return HealthCheck(self.provider, True, "ok")


class FakeNoPrefsClient:
    provider = "fake"
    model = "fake-model"

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        return ModelResponse(provider=self.provider, model=self.model, content='{"preferences": []}')

    def health_check(self) -> HealthCheck:
        return HealthCheck(self.provider, True, "ok")


class FakeFinalClient(FakeNoPrefsClient):
    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        return ModelResponse("claude", "fake", '{"passed":true,"summary":"Accepted","findings":[]}')


class FakeRouter:
    def __init__(self) -> None:
        self.local_client = FakeNoPrefsClient()
        self.claude_client = FakeFinalClient()

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        return ModelResponse(
            provider="fake", model="fake",
            content='{"operations":[{"operation":"create","path":"api.py","content":"pass\\n"}]}',
        )


class PassingTester:
    def run(self, project_root):
        from coding_agent.nodes.tester import CheckSummary, VerificationSummary
        return VerificationSummary(
            tests=[CheckSummary(name="tests", passed=True, skipped=False, detail="ok")],
            static_analysis=[],
        )


class PassingReviewer:
    def run(self, task, changed_files, test_output="", static_analysis_output=""):
        from coding_agent.nodes.reviewer import ReviewReport
        return ReviewReport(passed=True, results=[])


# ---------- ChromaStore (in-memory fallback) ----------

def test_chroma_store_add_and_search(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    store.add([
        MemoryRecord(id="r1", text="Python snake_case preferred", metadata={"type": "preference"}),
        MemoryRecord(id="r2", text="Use pytest for testing", metadata={"type": "preference"}),
    ])
    results = store.search("Python testing", top_k=5)
    assert len(results) >= 1
    assert any("Python" in r.text for r in results)


def test_chroma_store_delete(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    store.add([MemoryRecord(id="del1", text="to be removed", metadata={})])
    store.delete("del1")
    results = store.search("removed", top_k=5)
    assert not any(r.id == "del1" for r in results)


# ---------- PreferenceMemory ----------

def test_preference_memory_extracts_and_stores(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    mem = PreferenceMemory(store=store, extractor_client=FakeExtractorClient())
    prefs = mem.extract_and_store("build a REST API", "def main(): pass", "passed")
    assert len(prefs) == 2
    keys = {p.key for p in prefs}
    assert "language" in keys
    assert "style" in keys
    # preferences should be searchable
    results = store.search("language Python")
    assert any("Python" in r.text for r in results)


def test_preference_memory_skips_failed_delivery(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    mem = PreferenceMemory(store=store, extractor_client=FakeExtractorClient())
    prefs = mem.extract_and_store("build something", "code", "failed")
    assert prefs == []


def test_preference_memory_stores_rejection(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    mem = PreferenceMemory(store=store, extractor_client=FakeNoPrefsClient())
    mem.store_rejection("Use global state", "User prefers dependency injection")
    results = store.search("global state")
    assert any("Rejected" in r.text for r in results)


def test_preference_memory_stores_bug(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    mem = PreferenceMemory(store=store, extractor_client=FakeNoPrefsClient())
    mem.store_bug("utils.py", "KeyError on missing key", "Added .get() with default")
    results = store.search("KeyError utils.py")
    assert any("utils.py" in r.text for r in results)


# ---------- DecisionLog ----------

def test_decision_log_records_and_retrieves(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    log = DecisionLog(store=store, project="test-project")
    log.record(
        decision="Use FastAPI over Flask",
        rationale="Better async support and OpenAPI generation",
        alternatives=["Flask", "Django"],
    )
    decisions = log.get_decisions("FastAPI Flask web framework")
    assert len(decisions) >= 1
    assert any("FastAPI" in d.text for d in decisions)


# ---------- ContextInjector ----------

def test_context_injector_returns_empty_when_no_memory(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    injector = ContextInjector(store, top_k=5)
    task = TaskSpec(raw_input="build a calculator", mode=OperatingMode.GREENFIELD, summary="calculator")
    context = injector.build_context(task)
    assert context == ""


def test_context_injector_builds_context_from_stored_records(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    store.add([
        MemoryRecord(id="p1", text="Preference: language = Python", metadata={"type": "preference"}),
    ])
    injector = ContextInjector(store, top_k=5)
    task = TaskSpec(raw_input="build a Python calculator", mode=OperatingMode.GREENFIELD, summary="calculator")
    context = injector.build_context(task)
    assert "Python" in context
    assert "Relevant Memory Context" in context


def test_context_injector_inject_into_prompt(tmp_path):
    cfg = MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma")
    store = ChromaStore(cfg)
    store.add([
        MemoryRecord(id="p1", text="Preference: style = snake_case", metadata={"type": "preference"}),
    ])
    injector = ContextInjector(store, top_k=5)
    task = TaskSpec(raw_input="write a Python function", mode=OperatingMode.GREENFIELD, summary="function")
    result = injector.inject_into_prompt("Do the thing.", task)
    assert "snake_case" in result
    assert "Do the thing." in result


# ---------- AgentLoop integration ----------

def test_agent_loop_extracts_preferences_on_pass(tmp_path):
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs"),
        memory=MemoryConfig(enabled=True, persist_dir=tmp_path / ".chroma"),
    )
    router = FakeRouter()
    extractor = FakeExtractorClient()
    store = ChromaStore(config.memory)
    mem = PreferenceMemory(store=store, extractor_client=extractor)

    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=router,
        tester=PassingTester(),
        reviewer=PassingReviewer(),
        memory_store=store,
        preference_memory=mem,
    )
    result = loop.approve(loop.run("build a Python REST API").session_id)
    assert result.status == "passed"
    # Memory should now contain preference records
    records = store.search("language Python")
    assert any("Python" in r.text for r in records)


def test_persistent_collection_is_bound_to_the_resolved_project_root(tmp_path, monkeypatch):
    class Client:
        def get_or_create_collection(self, name):
            return collections.setdefault(name, object())

    collections = {}
    monkeypatch.setitem(sys.modules, "chromadb", SimpleNamespace(PersistentClient=lambda path: Client()))
    config = MemoryConfig(persist_dir=tmp_path / "shared-db")
    legacy = ChromaStore(config)
    first = ChromaStore(config, tmp_path / "first" / "app")
    reopened = ChromaStore(config, tmp_path / "first" / "nested" / ".." / "app")
    other = ChromaStore(config, tmp_path / "second" / "app")

    assert legacy._collection is collections["project_memory"]
    assert first._collection is reopened._collection
    assert len({legacy._collection, first._collection, other._collection}) == 3


def test_terminal_memory_and_prompt_context_are_project_scoped(tmp_path, monkeypatch):
    from coding_agent.interface.terminal_ui import TerminalUI

    monkeypatch.setitem(sys.modules, "chromadb", None)
    config = AppSettings(memory=MemoryConfig(persist_dir=tmp_path / "shared-db"))
    first = TerminalUI(config, tmp_path / "first" / "app")
    other = TerminalUI(config, tmp_path / "second" / "app")
    for ui, value in [(first, "one"), (other, "two")]:
        ui.project_root.mkdir(parents=True)
        (ui.project_root / "settings.py").write_text(f"def {value}():\n    return 1\n", encoding="utf-8")
        index = ui.project_indexer.build(ui.project_root)
        ui.memory_store.add_project_index(index)
        ui.decision_log.record("settings backend", f"use backend {value}")
        ui.preference_memory.store_bug("settings.py", "wrong default", f"use default {value}")

    task = first.intent_parser.parse("update settings")
    for ui, expected, foreign in [(first, "one", "two"), (other, "two", "one")]:
        context = ui.loop.context_injector.build_context(task)
        assert f"backend {expected}" in context and f"backend {foreign}" not in context
        assert f"default {expected}" in context and f"default {foreign}" not in context
        assert f"symbols {expected}" in context and f"symbols {foreign}" not in context
        assert ui.preference_memory.project == ui.decision_log.project == ui.memory_store.project
    with pytest.raises(ValueError, match="different project root"):
        first.memory_store.add_project_index(other.project_indexer.build(other.project_root))
