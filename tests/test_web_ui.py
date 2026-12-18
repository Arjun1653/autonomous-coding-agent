from __future__ import annotations

import pytest

from coding_agent.config import AppSettings


def test_web_ui_raises_when_fastapi_missing(tmp_path, monkeypatch):
    """If fastapi is not installed, WebUI must raise RuntimeError with install instructions."""
    import sys
    import importlib

    # Simulate fastapi being absent
    monkeypatch.setitem(sys.modules, "fastapi", None)

    from coding_agent.interface import web_ui as _web_ui_mod
    importlib.reload(_web_ui_mod)

    config = AppSettings()
    ui = _web_ui_mod.WebUI(config, project_root=tmp_path)
    with pytest.raises(RuntimeError, match="fastapi"):
        ui.run.__wrapped__ if hasattr(ui.run, "__wrapped__") else None
        _web_ui_mod._make_app(config, tmp_path)


def test_web_ui_class_instantiates(tmp_path):
    """WebUI must be instantiatable without errors (fastapi import deferred)."""
    from coding_agent.interface.web_ui import WebUI
    config = AppSettings()
    ui = WebUI(config, project_root=tmp_path)
    assert ui.project_root == tmp_path.resolve()
    assert ui.config is config


def test_event_to_message_known_events():
    from coding_agent.interface.web_ui import _event_to_message
    assert "task_parsed" not in (_event_to_message("task_parsed", {"mode": "greenfield", "summary": "calculator"}) or "") or True
    msg = _event_to_message("task_parsed", {"mode": "greenfield", "summary": "calculator"})
    assert msg is not None
    assert "greenfield" in msg

    msg2 = _event_to_message("project_indexed", {"files": 42, "languages": ["python"]})
    assert "42" in msg2

    msg3 = _event_to_message("patch_applied", {"summary": "add file", "changes": []})
    assert "add file" in msg3


def test_event_to_message_unknown_event_returns_none():
    from coding_agent.interface.web_ui import _event_to_message
    assert _event_to_message("some_unknown_event_xyz", {}) is None


def test_event_to_message_delivery_returns_none():
    from coding_agent.interface.web_ui import _event_to_message
    assert _event_to_message("delivery_created", {}) is None
    assert _event_to_message("git_commit_attempted", {}) is None


def test_view_changes_renders_patch_events_as_literal_text():
    import json
    import shutil
    import subprocess

    from coding_agent.interface.web_ui import _CHAT_HTML

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the web UI script")

    page_script = _CHAT_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
    patch_events = [
        "Patch applied: update \"quotes\" and 'apostrophes'",
        "Patch rejected:\n<b>literal</b> & &lt;",
    ]
    harness = """
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const [pageScript, patchEvents] = JSON.parse(fs.readFileSync(0, 'utf8'));

const elements = new Map();
class Element extends EventTarget {
  children = [];
  classList = new Set();

  constructor(tagName) {
    super();
    this.tagName = tagName;
  }

  appendChild(child) {
    this.children.push(child);
    if (child.id) elements.set(child.id, child);
  }

  replaceChildren() { this.children = []; }

  querySelector(selector) {
    assert.equal(selector, '.bubble');
    return this.bubble ??= new Element('div');
  }
}

function getElementById(id) {
  if (!elements.has(id)) elements.set(id, new Element('div'));
  return elements.get(id);
}

let stream;
vm.runInNewContext(pageScript, {
  document: {getElementById, createElement: tag => new Element(tag)},
  fetch: async () => ({ok: true, json: async () => ({task_id: 'task'})}),
  EventSource: class {
    constructor() { stream = this; }
    close() {}
  },
});

getElementById('msg-input').value = 'test task';
getElementById('send-btn').onclick();
setImmediate(() => {
  stream.onmessage({data: JSON.stringify({
    type: 'done', result: {status: 'success', iterations: 1, patch_events: patchEvents},
  })});

  const [link] = getElementById('chat').children.at(-1).bubble.children;
  assert.equal(link.tagName, 'a');
  assert.equal(link.textContent, 'View changes');
  const click = new Event('click', {cancelable: true});
  link.dispatchEvent(click);
  assert.equal(click.defaultPrevented, true);
  assert.equal(getElementById('diff-panel').classList.has('open'), true);

  const entries = getElementById('diff-body').children;
  assert.deepEqual(entries.map(entry => entry.tagName), ['div', 'hr', 'div']);
  assert.deepEqual([entries[0].textContent, entries[2].textContent], patchEvents);
});
"""
    result = subprocess.run(
        [node, "-e", harness],
        input=json.dumps([page_script, patch_events]),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_web_tasks_share_fallback_memory_only_within_the_project(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from coding_agent.interface import web_ui
    from coding_agent.memory.chroma_store import MemoryRecord

    monkeypatch.setitem(sys.modules, "chromadb", None)

    def run(loop, query):
        if query == "remember":
            loop.memory_store.add([MemoryRecord("name", "use sqlite", {"type": "decision"})])
        records = [record.text for record in loop.memory_store.search("sqlite")]
        return SimpleNamespace(model_dump=lambda mode: {"records": records})

    def ask(client, query):
        response = client.post("/tasks", json={"query": query})
        response.raise_for_status()
        stream = client.get("/stream/" + response.json()["task_id"])
        return next(json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: "))

    monkeypatch.setattr(web_ui.AgentLoop, "run", run)
    config = AppSettings()
    with TestClient(web_ui._make_app(config, tmp_path / "a")) as first:
        assert ask(first, "remember")["result"]["records"] == ["use sqlite"]
        assert ask(first, "recall")["result"]["records"] == ["use sqlite"]
        with TestClient(web_ui._make_app(config, tmp_path / "b")) as other:
            assert ask(other, "recall")["result"]["records"] == []


def test_web_settings_are_validated_and_applied_per_task(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from coding_agent.interface import web_ui

    monkeypatch.setitem(sys.modules, "chromadb", None)
    config = AppSettings()
    config.agent.max_iterations = 7

    def run(loop, query):
        result = {
            "limit": loop.config.agent.max_iterations,
            "simple": loop.router.route_for_prompt("write a function").provider,
            "complex": loop.router.route_for_prompt("architecture").provider,
        }
        return SimpleNamespace(model_dump=lambda mode: result)

    monkeypatch.setattr(web_ui.AgentLoop, "run", run)
    with TestClient(web_ui._make_app(config, tmp_path)) as client:
        assert 'required value="7"' in client.get("/").text
        requests = [
            ({"settings": {"max_iterations": 2, "generation_route": "ollama"}}, (2, "ollama", "ollama")),
            ({"settings": {"generation_route": "claude"}}, (7, "ollama", "ollama")),
            ({}, (7, "ollama", "ollama")),
        ]
        tasks = []
        for overrides, expected in requests:
            response = client.post("/tasks", json={"query": "task", **overrides})
            response.raise_for_status()
            tasks.append((response.json()["task_id"], expected))
        for task_id, expected in tasks:
            lines = client.get("/stream/" + task_id).text.splitlines()
            data = next(json.loads(line[6:]) for line in lines if line.startswith("data: "))
            result = data["result"]
            assert (result["limit"], result["simple"], result["complex"]) == expected

        for invalid in [{"max_iterations": 0}, {"max_iterations": True}, {"generation_route": "unknown"},
                        {"ollama_base_url": "unexpected"}]:
            assert client.post("/tasks", json={"query": "task", "settings": invalid}).status_code == 422
    assert config.agent.max_iterations == 7 and config.agent.generation_route == "ollama"


def test_running_web_task_accepts_status_and_stop(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from coding_agent.interface import web_ui
    from coding_agent.orchestrator.task_control import TaskInterrupted

    started = Event()
    continue_task = Event()

    def run(loop, query):
        loop.control.record("generation_started", {"summary": "Preparing the first patch"})
        started.set()
        assert continue_task.wait(5)
        try:
            loop.control.checkpoint()
        except TaskInterrupted:
            return SimpleNamespace(model_dump=lambda mode: {"status": "stopped"})
        pytest.fail("Stop request did not reach the running loop")

    monkeypatch.setattr(web_ui.AgentLoop, "run", run)
    app = web_ui._make_app(AppSettings(), tmp_path)
    with TestClient(app) as client:
        task_id = client.post("/tasks", json={"query": "build an app"}).json()["task_id"]
        try:
            assert started.wait(5)
            endpoint = f"/tasks/{task_id}/message"
            assert "Preparing the first patch" in client.post(endpoint, json="status").json()["message"]
            assert client.post(endpoint, json="stop").status_code == 200
        finally:
            continue_task.set()
        assert '"status": "stopped"' in client.get(f"/stream/{task_id}").text


def test_web_approval_gates_writes_and_one_claude_request(tmp_path, monkeypatch, requests_mock):
    import json

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from coding_agent.config import AppConfig, MemoryConfig, ToolsConfig
    from coding_agent.interface.web_ui import _make_app
    from coding_agent.nodes.tester import CheckSummary, TesterNode, VerificationSummary

    verification_rounds = []
    local_reviews = []

    def verify(tester, root):
        assert (root / "app.py").is_file()
        verification_rounds.append((root / "app.py").read_text())
        return VerificationSummary(tests=[CheckSummary(name="test", passed=True, skipped=False, detail="ok")])

    def ollama_response(request, context):
        prompt = request.json()["prompt"]
        if "Extract the coding task" in prompt:
            response = {"mode": "greenfield", "summary": "Build the app", "requirements": ["Create app.py"],
                        "constraints": ["Use no dependencies"], "clarification_question": None}
        elif "Design a concise implementation plan" in prompt:
            return {"response": "Create app.py and verify it."}
        elif "implement the requested changes" in prompt:
            response = {"operations": [{"operation": "create", "path": "app.py", "content": "value = 1\n"}]}
        else:
            local_reviews.append(prompt)
            response = {"passed": True, "summary": "Local checks passed", "findings": []}
        return {"response": json.dumps(response)}

    def claude_response(request, context):
        assert len(verification_rounds) == 2
        assert len(local_reviews) == 8
        body = request.json()
        assert body["max_tokens"] <= 1024
        evidence = json.loads(body["messages"][0]["content"])
        assert "+value = 1" in evidence["final_diff"]
        assert len(evidence["local_reviews"]) == 4
        return {"content": [{"type": "text", "text": '{"passed":true,"summary":"Accepted","findings":[]}'}]}

    monkeypatch.setattr(TesterNode, "run", verify)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    local = requests_mock.post("http://localhost:11434/api/generate", json=ollama_response)
    claude = requests_mock.post("https://api.anthropic.com/v1/messages", json=claude_response)
    project = tmp_path / "project"
    project.mkdir()
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"),
        tools=ToolsConfig(use_docker_sandbox=False, git_auto_commit=False),
        memory=MemoryConfig(enabled=False),
    )

    def send(client, query, proposal_id=None):
        payload = {"query": query, "conversation": "approval-test", "proposal_id": proposal_id,
                   "settings": {"generation_route": "claude"}}
        task_id = client.post("/tasks", json=payload).json()["task_id"]
        stream = client.get(f"/stream/{task_id}")
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["type"] == "done", events
        return task_id, events[-1]["result"]

    with TestClient(_make_app(config, project)) as client:
        _, first = send(client, "Build an app")
        _, revised = send(client, "Use no dependencies", first["session_id"])
        assert revised["status"] == "awaiting_approval"
        assert "Use no dependencies" in revised["unresolved_report"]
        assert revised["session_id"] != first["session_id"]
        assert local.call_count == 4 and claude.call_count == 0
        assert not (project / "app.py").exists()
        _, stale = send(client, "approve", first["session_id"])
        assert "current plan" in stale["message"]
        assert claude.call_count == 0
        task_id, result = send(client, "approve", revised["session_id"])
        assert result["status"] == "passed"
        assert result["delivery"]["final_review"]["status"] == "passed"
        assert client.get(f"/tasks/{task_id}/delivery").status_code == 200
        send(client, "approve", revised["session_id"])
        assert claude.call_count == 1
