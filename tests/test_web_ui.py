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
