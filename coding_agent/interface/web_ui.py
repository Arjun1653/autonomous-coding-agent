from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from coding_agent.config import AppSettings, GenerationRoute
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.orchestrator.graph import AgentLoop, AgentLoopResult
from coding_agent.orchestrator.router import ModelRouter


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_iterations: int | None = Field(default=None, ge=1, strict=True)
    generation_route: GenerationRoute | None = None


_CHAT_HTML = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Autonomous Coding Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#0d1117; --surface:#161b22; --border:#30363d; --accent:#58a6ff;
          --text:#e6edf3; --sub:#8b949e; --green:#3fb950; --red:#f85149;
          --yellow:#d29922; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif;
         display: flex; flex-direction: column; height: 100vh; }
  header { background: var(--surface); border-bottom: 1px solid var(--border);
           padding: 12px 20px; display: flex; align-items: center; gap: 12px; }
  header h1 { font-size: 1rem; font-weight: 600; color: var(--accent); }
  #status-dot { width:10px; height:10px; border-radius:50%; background:var(--green); }
  #status-dot.busy { background: var(--yellow); animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
  #chat { flex:1; overflow-y:auto; padding:20px; display:flex; flex-direction:column; gap:12px; }
  .msg { display:flex; gap:12px; max-width:860px; width:100%; }
  .msg.user { align-self:flex-end; flex-direction:row-reverse; }
  .bubble { padding:10px 14px; border-radius:10px; line-height:1.55; white-space:pre-wrap;
            word-break:break-word; font-size:.9rem; }
  .msg.agent .bubble { background:var(--surface); border:1px solid var(--border); }
  .view-changes { color:var(--accent); margin-left:.25em; }
  .msg.user  .bubble { background:#1f3048; border:1px solid #2d4a6e; }
  .msg.system .bubble { background:#1a1f24; border:1px solid var(--border);
                        color:var(--sub); font-size:.8rem; font-family:monospace; }
  .avatar { width:32px; height:32px; border-radius:50%; display:flex; align-items:center;
            justify-content:center; font-size:.75rem; font-weight:700; flex-shrink:0; }
  .msg.agent .avatar { background:#1f3048; color:var(--accent); }
  .msg.user  .avatar { background:#2d3b4e; color:#79c0ff; }
  pre { background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:10px;
        overflow-x:auto; font-size:.82rem; margin-top:6px; }
  code { font-family:'Cascadia Code','Fira Code',monospace; }
  .diff-add { color: var(--green); }
  .diff-rem { color: var(--red); }
  #input-area { background:var(--surface); border-top:1px solid var(--border);
                padding:14px 20px; display:flex; gap:10px; }
  #msg-input { flex:1; background:var(--bg); border:1px solid var(--border); color:var(--text);
               border-radius:8px; padding:10px 14px; font-size:.9rem; resize:none;
               outline:none; font-family:inherit; }
  #msg-input:focus { border-color:var(--accent); }
  button { background:var(--accent); color:#0d1117; border:none; border-radius:8px;
           padding:10px 20px; font-weight:600; cursor:pointer; font-size:.9rem; }
  button:hover { opacity:.88; }
  button:disabled { opacity:.4; cursor:not-allowed; }
  .secondary { background:transparent; color:var(--text); border:1px solid var(--border); }
  #settings-open { margin-left:auto; padding:6px 12px; }
  #settings-dialog { margin:auto; width:min(390px, calc(100% - 24px)); padding:24px;
                     border:1px solid var(--border); border-radius:12px;
                     background:var(--surface); color:var(--text); }
  #settings-dialog::backdrop { background:rgba(0,0,0,.62); }
  #settings-form { display:grid; gap:16px; }
  #settings-form h2 { font-size:1.15rem; }
  #settings-form p { color:var(--sub); font-size:.85rem; line-height:1.5; }
  #settings-form label { display:grid; gap:6px; font-size:.9rem; }
  #settings-form input, #settings-form select { padding:9px; font:inherit; color:var(--text);
      background:var(--bg); border:1px solid var(--border); border-radius:6px; color-scheme:dark; }
  .settings-actions { display:flex; align-items:center; flex-wrap:wrap; gap:8px; }
  .settings-actions button { padding:8px 12px; }
  #settings-reset { margin-right:auto; padding-left:0; background:none; color:var(--accent); }
  #diff-panel { display:none; position:fixed; top:0; right:0; width:480px; height:100vh;
                background:var(--surface); border-left:1px solid var(--border);
                z-index:100; flex-direction:column; }
  #diff-panel.open { display:flex; }
  #diff-header { padding:12px 16px; border-bottom:1px solid var(--border);
                 display:flex; justify-content:space-between; align-items:center; }
  #diff-body { flex:1; overflow:auto; padding:16px; font-family:monospace; font-size:.82rem;
               white-space:pre-wrap; }
  #diff-body hr { border-color:var(--border); margin:8px 0; }
  #diff-close { background:none; color:var(--sub); border:1px solid var(--border);
                padding:4px 10px; font-size:.8rem; }
</style>
</head>
<body>
<header>
  <div id="status-dot"></div>
  <h1>Autonomous Coding Agent</h1>
  <span id="status-text" style="color:var(--sub);font-size:.85rem;">Ready</span>
  <button id="settings-open" class="secondary" aria-haspopup="dialog">Settings</button>
</header>
<dialog id="settings-dialog" aria-labelledby="settings-title" aria-describedby="settings-scope">
  <form id="settings-form">
    <h2 id="settings-title">Session settings</h2>
    <p id="settings-scope">Applies to new tasks in this tab.</p>
    <label>Maximum iterations
      <input id="settings-iterations" type="number" min="1" max="9007199254740991" step="1" required value="__MAX_ITERATIONS__">
    </label>
    <label>Code generation model
      <select id="settings-route" data-default="__GENERATION_ROUTE__">
        <option value="auto">Automatic routing</option>
        <option value="ollama">Ollama (local)</option>
        <option value="claude">Claude</option>
      </select>
    </label>
    <div class="settings-actions">
      <button type="button" id="settings-reset">Use defaults</button>
      <button type="button" id="settings-cancel" class="secondary">Cancel</button>
      <button type="submit">Apply</button>
    </div>
  </form>
</dialog>
<div id="chat"></div>
<div id="input-area">
  <textarea id="msg-input" rows="2" placeholder="Type a task or question… (Enter to send, Shift+Enter for newline)"></textarea>
  <button id="send-btn">Send</button>
</div>

<div id="diff-panel">
  <div id="diff-header">
    <strong>File Changes</strong>
    <button id="diff-close" onclick="closeDiff()">Close</button>
  </div>
  <div id="diff-body"></div>
</div>

<script>
const chat = document.getElementById('chat');
const input = document.getElementById('msg-input');
const sendBtn = document.getElementById('send-btn');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');

let currentEventSource = null;

const settingsDialog = document.getElementById('settings-dialog');
const iterationsInput = document.getElementById('settings-iterations');
const routeInput = document.getElementById('settings-route');
const storageKey = 'agent-session-settings:__PROJECT_KEY__';
let settings = {};
try {
  const saved = JSON.parse(sessionStorage.getItem(storageKey)) || {};
  if (Number.isSafeInteger(saved.max_iterations) && saved.max_iterations >= 1)
    settings.max_iterations = saved.max_iterations;
  if (Array.from(routeInput.options).some(option => option.value === saved.generation_route))
    settings.generation_route = saved.generation_route;
} catch { /* Tab settings still work when browser storage is unavailable. */ }

function fillSettings(values) {
  iterationsInput.value = values.max_iterations ?? iterationsInput.defaultValue;
  routeInput.value = values.generation_route ?? routeInput.dataset.default;
}

document.getElementById('settings-open').onclick = () => {
  fillSettings(settings);
  settingsDialog.showModal();
};
document.getElementById('settings-reset').onclick = () => fillSettings({});
document.getElementById('settings-cancel').onclick = () => settingsDialog.close();
document.getElementById('settings-form').onsubmit = event => {
  event.preventDefault();
  settings = {};
  if (iterationsInput.valueAsNumber !== Number(iterationsInput.defaultValue))
    settings.max_iterations = iterationsInput.valueAsNumber;
  if (routeInput.value !== routeInput.dataset.default)
    settings.generation_route = routeInput.value;
  try { sessionStorage.setItem(storageKey, JSON.stringify(settings)); } catch {}
  settingsDialog.close();
};

function setStatus(busy, text) {
  statusDot.className = busy ? 'busy' : '';
  statusText.textContent = text;
  sendBtn.disabled = busy;
}

function addMessage(role, content, id) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (id) div.id = id;
  const label = role === 'user' ? 'You' : role === 'agent' ? 'AI' : 'SYS';
  div.innerHTML = `<div class="avatar">${label}</div><div class="bubble">${escHtml(content)}</div>`;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function updateMessage(id, content) {
  const el = document.getElementById(id);
  if (el) el.querySelector('.bubble').textContent = content;
  chat.scrollTop = chat.scrollHeight;
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function showDiff(patchEvents) {
  const panel = document.getElementById('diff-panel');
  const body = document.getElementById('diff-body');
  body.replaceChildren();
  patchEvents.forEach((patchEvent, index) => {
    if (index > 0) body.appendChild(document.createElement('hr'));
    const entry = document.createElement('div');
    entry.textContent = patchEvent;
    body.appendChild(entry);
  });
  panel.classList.add('open');
}

function closeDiff() {
  document.getElementById('diff-panel').classList.remove('open');
}

function sendMessage() {
  const text = input.value.trim();
  if (!text || sendBtn.disabled) return;
  input.value = '';
  addMessage('user', text);
  setStatus(true, 'Working…');

  const agentId = 'agent-' + Date.now();
  const agentDiv = addMessage('agent', '…', agentId);

  let buffer = '';

  fetch('/tasks', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: text, settings})
  }).then(r => {
    if (!r.ok) return r.text().then(t => Promise.reject(new Error(r.status + ': ' + t)));
    return r.json();
  }).then(({task_id}) => {
    currentEventSource = new EventSource('/stream/' + task_id);
    currentEventSource.onmessage = onSSEMessage;
    currentEventSource.onerror = onSSEError;
  }).catch((err) => {
    updateMessage(agentId, 'Error submitting task: ' + (err && err.message || err));
    setStatus(false, 'Error');
  });

  function onSSEMessage(e) {
    const data = JSON.parse(e.data);
    if (data.type === 'progress') {
      buffer += (buffer ? '\\n' : '') + data.message;
      updateMessage(agentId, buffer);
    } else if (data.type === 'done') {
      const r = data.result;
      let summary = `Status: ${r.status}\\nIterations: ${r.iterations}`;
      if (r.unresolved_report) summary += '\\n\\n' + r.unresolved_report;
      if (r.dependency_notes?.length) summary += '\\n\\n' + r.dependency_notes.join('\\n');
      if (r.audit_report) {
        summary += `\\n\\nAudit: ${r.audit_report.issues_found} issues found, ${r.audit_report.issues_remaining} remaining.`;
      }
      buffer = summary;
      updateMessage(agentId, buffer);
      if (r.patch_events && r.patch_events.length) {
        const link = document.createElement('a');
        link.href = '#';
        link.className = 'view-changes';
        link.textContent = 'View changes';
        link.addEventListener('click', event => {
          event.preventDefault();
          showDiff(r.patch_events);
        });
        document.getElementById(agentId).querySelector('.bubble').appendChild(link);
      }
      setStatus(false, 'Ready');
      currentEventSource.close();
    } else if (data.type === 'error') {
      updateMessage(agentId, 'Error: ' + data.message);
      setStatus(false, 'Error');
      currentEventSource.close();
    }
  }

  function onSSEError() {
    setStatus(false, 'Connection error');
    if (currentEventSource) currentEventSource.close();
  }
}

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
document.getElementById('send-btn').onclick = sendMessage;

// Show welcome
addMessage('agent', 'Ready. Describe a task, ask me to debug your project, or add a feature.');
</script>
</body>
</html>
"""


def _make_app(config: AppSettings, project_root: Path):
    """Build and return the FastAPI application. Import guards keep fastapi optional."""
    try:
        from fastapi import FastAPI, Body
        from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    except ImportError as exc:
        raise RuntimeError(
            "Web UI requires fastapi and uvicorn. "
            "Install with: pip install 'autonomous-coding-agent[web]'"
        ) from exc

    app = FastAPI(title="Autonomous Coding Agent", docs_url=None, redoc_url=None)
    health_router = ModelRouter(config)
    memory_store = ChromaStore(config.memory, project_root)
    project_key = uuid.uuid5(uuid.NAMESPACE_URL, memory_store.project).hex

    # task_id -> progress_queue; cleaned up after the stream closes
    _tasks: dict[str, queue.Queue] = {}

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (
            _CHAT_HTML.replace("__MAX_ITERATIONS__", str(config.agent.max_iterations))
            .replace("__GENERATION_ROUTE__", config.agent.generation_route)
            .replace("__PROJECT_KEY__", project_key)
        )

    @app.post("/tasks")
    async def create_task(query: str = Body(default=""), settings: SessionSettings | None = Body(default=None)):
        task_config = config.model_copy(deep=True)
        if settings is not None:
            task_config.agent = task_config.agent.model_copy(update=settings.model_dump(exclude_none=True))
        task_id = uuid.uuid4().hex
        progress_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        _tasks[task_id] = progress_queue

        def run_loop():
            # Fresh AgentLoop per request — avoids shared _failure_counts and
            # the logger monkey-patching race that occurred with a shared instance.
            try:
                request_loop = AgentLoop(config=task_config, project_root=project_root, memory_store=memory_store)
                original_write = request_loop.logger.write_event

                def emit_write(session_id, event_type, payload):
                    original_write(session_id, event_type, payload)
                    msg = _event_to_message(event_type, payload)
                    if msg:
                        progress_queue.put({"type": "progress", "message": msg})

                request_loop.logger.write_event = emit_write
                result = request_loop.run(query)
                progress_queue.put({"type": "done", "result": _serialise_result(result)})
            except Exception as exc:
                progress_queue.put({"type": "error", "message": str(exc)})

        threading.Thread(target=run_loop, daemon=True).start()
        return {"task_id": task_id}

    @app.get("/stream/{task_id}")
    async def stream(task_id: str):
        pq = _tasks.get(task_id)
        if pq is None:
            return JSONResponse({"error": "unknown task"}, status_code=404)

        async def event_generator():
            while True:
                try:
                    item = pq.get_nowait()
                    yield f"data: {json.dumps(item)}\n\n"
                    if item["type"] in {"done", "error"}:
                        _tasks.pop(task_id, None)
                        break
                except queue.Empty:
                    yield ": heartbeat\n\n"
                    await asyncio.sleep(0.2)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/health")
    async def health():
        checks = health_router.health_checks()
        return JSONResponse({"models": [{"provider": c.provider, "available": c.available, "detail": c.detail} for c in checks]})

    return app


def _event_to_message(event_type: str, payload: dict) -> str | None:
    labels = {
        "task_parsed": lambda p: f"Task parsed: {p.get('mode', '')} — {p.get('summary', '')}",
        "project_indexed": lambda p: f"Indexed {p.get('files', 0)} files ({', '.join(str(l) for l in p.get('languages', []))})",
        "plan_created": lambda p: f"Plan ready: {p.get('summary', '')}",
        "generation_completed": lambda p: f"Generation done via {p.get('provider', '')}:{p.get('model', '')}",
        "verification_completed": lambda p: f"Checks passed={p.get('checks_passed')} review_passed={p.get('review_passed')}",
        "fix_attempted": lambda p: f"Fix attempt {p.get('iteration', '')} via {p.get('provider', '')} (escalated={p.get('escalated')})",
        "patch_applied": lambda p: f"Patch applied: {p.get('summary', '')}",
        "patch_rejected": lambda p: f"Patch rejected at iteration {p.get('iteration', '')}: {p.get('reason', '')}",
        "audit_scanned": lambda p: f"Audit scan {p['iteration']}: {p['issues_remaining']} open, {p['clean_passes']} consecutive clean",
        "audit_completed": lambda p: f"Audit: {p.get('files_scanned', 0)} files, {p.get('issues_found', 0)} issues found",
        "preferences_extracted": lambda p: f"Preferences extracted: {', '.join(p.get('keys', []))}",
        "git_commit_attempted": lambda p: None,
        "delivery_created": lambda p: None,
        "memory_context_injected": lambda p: f"Memory context injected ({p.get('length', 0)} chars)",
    }
    handler = labels.get(event_type)
    if handler is None:
        return None
    return handler(payload)


def _serialise_result(result) -> dict:
    d = result.model_dump(mode="json")
    # audit_report may have Path objects
    if d.get("audit_report_path"):
        d["audit_report_path"] = str(d["audit_report_path"])
    if d.get("log_path"):
        d["log_path"] = str(d["log_path"])
    return d


class WebUI:
    def __init__(self, config: AppSettings, project_root: Path | str = ".") -> None:
        self.config = config
        self.project_root = Path(project_root).resolve()

    def run(self, host: str = "127.0.0.1", port: int = 7860) -> None:
        try:
            import uvicorn
        except ImportError as exc:
            raise RuntimeError(
                "Web UI requires uvicorn. Install with: pip install 'autonomous-coding-agent[web]'"
            ) from exc

        app = _make_app(self.config, self.project_root)
        print(f"  Web UI running at http://{host}:{port}")
        uvicorn.run(app, host=host, port=port, log_level="warning")
