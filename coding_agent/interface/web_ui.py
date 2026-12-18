from __future__ import annotations

import asyncio
import json
import queue
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from coding_agent.config import AppSettings, GenerationRoute
from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.nodes.planner import revise_proposal
from coding_agent.orchestrator.chat_agent import ChatAgent
from coding_agent.orchestrator.graph import AgentLoop, AgentLoopResult
from coding_agent.orchestrator.intent_parser import is_task_request
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.orchestrator.session_context import SessionContext
from coding_agent.orchestrator.task_control import TaskControl, task_instruction
from coding_agent.tools.git_manager import GitManager


class SessionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_iterations: int | None = Field(default=None, ge=1, strict=True)
    generation_route: GenerationRoute | None = None
    skip_performance_review: bool | None = None


@dataclass
class BrowserSession:
    context: SessionContext = field(default_factory=SessionContext)
    last_result: AgentLoopResult | None = None
    last_audit_report: Path | None = None
    clarification: str | None = None
    skip_performance: bool = False
    proposal: tuple[AgentLoop, AgentLoopResult] | None = None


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
let currentTaskId = null;
let proposalId = null;
let redirectQuery = '';
let busy = false;
const conversation = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;

const settingsDialog = document.getElementById('settings-dialog');
const iterationsInput = document.getElementById('settings-iterations');
const storageKey = 'agent-session-settings:__PROJECT_KEY__';
let settings = {};
try {
  const saved = JSON.parse(sessionStorage.getItem(storageKey)) || {};
  if (Number.isSafeInteger(saved.max_iterations) && saved.max_iterations >= 1)
    settings.max_iterations = saved.max_iterations;
} catch { /* Tab settings still work when browser storage is unavailable. */ }

function fillSettings(values) {
  iterationsInput.value = values.max_iterations ?? iterationsInput.defaultValue;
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
  try { sessionStorage.setItem(storageKey, JSON.stringify(settings)); } catch {}
  settingsDialog.close();
};

function setStatus(busy, text) {
  statusDot.className = busy ? 'busy' : '';
  statusText.textContent = text;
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
  if (!text || (busy && !currentTaskId)) return;
  input.value = '';
  addMessage('user', text);
  if (busy) {
    fetch(`/tasks/${currentTaskId}/message`, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(text)
    }).then(response => response.json()).then(reply => {
      addMessage('agent', reply.message || 'This task has already ended.');
      if (reply.redirect) {
        redirectQuery = reply.redirect;
        if (!busy) startRedirect();
      }
    }).catch(() => addMessage('agent', 'Could not reach the running task.'));
    return;
  }
  busy = true;
  setStatus(true, 'Working…');

  const agentId = 'agent-' + Date.now();
  const agentDiv = addMessage('agent', '…', agentId);

  let buffer = '';

  fetch('/tasks', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: text, settings, conversation, proposal_id: proposalId})
  }).then(r => {
    if (!r.ok) return r.text().then(t => Promise.reject(new Error(r.status + ': ' + t)));
    return r.json();
  }).then(({task_id}) => {
    currentTaskId = task_id;
    currentEventSource = new EventSource('/stream/' + task_id);
    currentEventSource.onmessage = onSSEMessage;
    currentEventSource.onerror = onSSEError;
  }).catch((err) => {
    updateMessage(agentId, 'Error submitting task: ' + (err && err.message || err));
    busy = false;
    setStatus(false, 'Error');
  });

  function onSSEMessage(e) {
    const data = JSON.parse(e.data);
    if (data.type === 'progress') {
      buffer += (buffer ? '\\n' : '') + data.message;
      updateMessage(agentId, buffer);
    } else if (data.type === 'done') {
      const r = data.result;
      const awaitingApproval = r.status === 'awaiting_approval';
      let summary = awaitingApproval ? r.unresolved_report : r.message || `Status: ${r.status}\\nIterations: ${r.iterations}`;
      if (r.unresolved_report && !awaitingApproval) summary += '\\n\\n' + r.unresolved_report;
      if (r.delivery?.notes?.length && r.status === 'passed') summary += '\\n\\n' + r.delivery.notes.join('\\n');
      if (r.dependency_notes?.length) summary += '\\n\\n' + r.dependency_notes.join('\\n');
      if (r.audit_report) {
        summary += '\\n\\n' + r.generation;
      }
      buffer = summary;
      updateMessage(agentId, buffer);
      if (awaitingApproval) {
        const shownPlan = r.session_id;
        proposalId = shownPlan;
        const button = document.createElement('button');
        button.className = 'secondary';
        button.textContent = 'Approve plan';
        button.addEventListener('click', () => {
          if (busy || proposalId !== shownPlan) return;
          input.value = 'approve';
          sendMessage();
        });
        agentDiv.querySelector('.bubble').appendChild(button);
      } else if (r.status || r.clear_proposal) {
        proposalId = null;
      }
      const diffs = r.patch_diffs?.length ? r.patch_diffs : r.patch_events;
      if (diffs?.length) {
        const link = document.createElement('a');
        link.href = '#';
        link.className = 'view-changes';
        link.textContent = 'View changes';
        link.addEventListener('click', event => {
          event.preventDefault();
          showDiff(diffs);
        });
        document.getElementById(agentId).querySelector('.bubble').appendChild(link);
      }
      if (r.delivery?.bundle_path) {
        const link = document.createElement('a');
        link.href = `/tasks/${currentTaskId}/delivery`;
        link.className = 'view-changes';
        link.textContent = 'Download delivery';
        agentDiv.querySelector('.bubble').appendChild(link);
      }
      busy = false;
      currentTaskId = null;
      setStatus(false, awaitingApproval ? 'Awaiting approval' : 'Ready');
      currentEventSource.close();
      startRedirect();
    } else if (data.type === 'error') {
      updateMessage(agentId, 'Error: ' + data.message);
      busy = false;
      currentTaskId = null;
      setStatus(false, 'Error');
      currentEventSource.close();
    }
  }

  function onSSEError() {
    busy = false;
    currentTaskId = null;
    setStatus(false, 'Connection error');
    if (currentEventSource) currentEventSource.close();
  }
}

function startRedirect() {
  if (!redirectQuery) return;
  input.value = redirectQuery;
  redirectQuery = '';
  sendMessage();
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
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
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
    controls: dict[str, tuple[TaskControl, AppSettings, BrowserSession | None]] = {}
    conversations: OrderedDict[str, BrowserSession] = OrderedDict()
    deliveries: OrderedDict[str, Path] = OrderedDict()
    project_lock = threading.Lock()
    delivery_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (
            _CHAT_HTML.replace("__MAX_ITERATIONS__", str(config.agent.max_iterations))
            .replace("__PROJECT_KEY__", project_key)
        )

    @app.post("/tasks")
    async def create_task(
        query: str = Body(default=""), settings: SessionSettings | None = Body(default=None),
        conversation: str | None = Body(default=None, max_length=100),
        proposal_id: str | None = Body(default=None, max_length=100),
    ):
        task_config = config.model_copy(deep=True)
        if settings is not None:
            task_config.agent = task_config.agent.model_copy(update=settings.model_dump(exclude_none=True))
        task_id = uuid.uuid4().hex
        progress_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        _tasks[task_id] = progress_queue
        interactive = bool(conversation)
        conversation = conversation or uuid.uuid4().hex
        session = conversations.setdefault(conversation, BrowserSession())
        conversations.move_to_end(conversation)
        if len(conversations) > 100:
            conversations.popitem(last=False)

        def emit_progress(event_type: str, payload: dict) -> None:
            message = _event_to_message(event_type, payload)
            if message:
                progress_queue.put({"type": "progress", "message": message})

        control = TaskControl(emit_progress)
        controls[task_id] = control, task_config, session

        def done(message: str, *, clear_proposal: bool = False) -> None:
            progress_queue.put({"type": "done", "result": {"message": message, "clear_proposal": clear_proposal}})

        def run_loop():
            try:
                with project_lock:
                    request = query.strip()
                    action, detail = task_instruction(request)
                    lower = request.lower().rstrip("?.!")
                    if action == "skip_performance":
                        session.skip_performance = True
                        done("Performance review will be skipped for this browser session.")
                        return
                    if action == "stop":
                        session.clarification = None
                        done("Plan cancelled." if session.proposal else "There is no running task.", clear_proposal=True)
                        session.proposal = None
                        return
                    if action == "approve":
                        pending = session.proposal
                        if pending is None or pending[1].session_id != proposal_id:
                            done("Approve the current plan using its approval button or proposal ID.")
                            return
                        request_loop, proposal = pending
                        session.proposal = None
                        request_loop.control = control
                        if session.skip_performance:
                            request_loop.config.agent.skip_performance_review = True
                        controls[task_id] = control, request_loop.config, session
                        result = request_loop.approve(proposal.session_id)
                    elif session.proposal is not None:
                        _, proposal = session.proposal
                        if action == "status":
                            progress_queue.put({"type": "done", "result": _serialise_result(proposal)})
                            return
                        session.proposal = None
                        request = detail if action == "redirect" else revise_proposal(proposal.task, proposal.plan, request)
                        request_loop, result = draft(request)
                    elif interactive:
                        if lower in {"rollback", "roll back the last change", "revert the last agent commit"}:
                            done(GitManager(project_root).revert_last_agent_commit())
                            return
                        latest = session.last_result
                        if lower == "show me the audit report":
                            path = session.last_audit_report
                            done(path.read_text(encoding="utf-8") if path and path.is_file() else "No audit report is available in this session.")
                            return
                        if latest and lower in {"what files did you touch", "what did you change"}:
                            done("\n".join(latest.patch_diffs or latest.delivery.changed_files) or "No file changes.")
                            return
                        if session.clarification is not None:
                            request = f"{session.clarification}\n\nUser clarification: {request}"
                            session.clarification = None
                        elif not (is_task_request(request) or lower.startswith("loop ")):
                            chat = ChatAgent(task_config, project_root, memory_store=memory_store,
                                             session_context=session.context)
                            done(chat.respond(request).content)
                            return
                        if request.lower().startswith("loop "):
                            request = request[5:]
                        request_loop, result = draft(request)
                    else:
                        request_loop, result = draft(request)
                    if isinstance(result, AgentLoopResult):
                        if result.status == "awaiting_approval":
                            session.proposal = (request_loop, result)
                        if result.status == "clarification":
                            session.clarification = request
                        if result.status not in {"awaiting_approval", "clarification"}:
                            session.last_result = result
                        if result.audit_report_path:
                            session.last_audit_report = result.audit_report_path
                        if result.delivery.bundle_path:
                            with delivery_lock:
                                deliveries[task_id] = result.delivery.bundle_path.resolve()
                                if len(deliveries) > 100:
                                    deliveries.popitem(last=False)
                progress_queue.put({"type": "done", "result": _serialise_result(result)})
            except Exception as exc:
                progress_queue.put({"type": "error", "message": str(exc)})

        def draft(request: str) -> tuple[AgentLoop, AgentLoopResult]:
            if session.skip_performance:
                task_config.agent.skip_performance_review = True
            loop = AgentLoop(config=task_config, project_root=project_root, memory_store=memory_store,
                             session_context=session.context, control=control)
            return loop, loop.run(request)

        threading.Thread(target=run_loop, daemon=True).start()
        return {"task_id": task_id, "conversation": conversation}

    @app.post("/tasks/{task_id}/message")
    def message(task_id: str, text: str = Body(..., max_length=4000)):
        state = controls.get(task_id)
        if state is None:
            return JSONResponse({"message": "This task has already ended."}, status_code=404)
        control, task_config, session = state
        action, detail = task_instruction(text)
        if action in {"stop", "redirect"}:
            control.request_stop()
            return {"message": "Stopping at the next safe step.", "redirect": detail}
        if action == "skip_performance":
            task_config.agent.skip_performance_review = True
            if session is not None:
                session.skip_performance = True
            return {"message": "Performance review will be skipped on subsequent reviews this session."}
        if action == "status":
            return {"message": control.status()}
        try:
            answer = health_router.local_client.generate(
                f"Progress: {control.status()}\nQuestion: {text}",
                system_prompt="Answer briefly using only the supplied task progress.",
            )
            return {"message": answer.content}
        except Exception:
            return {"message": control.status()}

    @app.get("/tasks/{task_id}/delivery")
    async def get_delivery(task_id: str):
        with delivery_lock:
            path = deliveries.get(task_id)
        if path is None or not path.is_file():
            return JSONResponse({"error": "Delivery not found"}, status_code=404)
        return FileResponse(path, filename=path.name, media_type="application/zip")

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
                        controls.pop(task_id, None)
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
        "plan_approved": lambda p: "Plan approved. Starting local work.",
        "final_review_started": lambda p: "Local verification is complete. Requesting the final Claude review…",
        "generation_started": lambda p: "Generating code…",
        "verification_started": lambda p: f"Running verification checks for iteration {p['iteration']}…",
        "review_started": lambda p: f"Running model review for iteration {p['iteration']}…",
        "reproduction_started": lambda p: "Running baseline tests in the sandbox…",
        "reproduction_completed": lambda p: p.get("summary", ""),
        "generation_completed": lambda p: f"Generation done via {p.get('provider', '')}:{p.get('model', '')}",
        "verification_completed": lambda p: f"Checks passed={p.get('checks_passed')} review_passed={p.get('review_passed')}",
        "local_clean_rounds": lambda p: p["summary"],
        "fix_attempted": lambda p: f"Fix attempt {p.get('iteration', '')} via {p.get('provider', '')} (escalated={p.get('escalated')})",
        "patch_applied": lambda p: f"Patch applied: {p.get('summary', '')}",
        "patch_rejected": lambda p: f"Patch rejected at iteration {p.get('iteration', '')}: {p.get('reason', '')}",
        "audit_started": lambda p: f"Scanning the project for audit iteration {p['iteration']}…",
        "audit_file_completed": lambda p: p["summary"],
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
