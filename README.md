# Autonomous Coding Agent

A self-correcting, agentic coding system that writes, debugs, tests, reviews, and iteratively fixes code on your behalf. Powered by **Claude** (Anthropic) for complex reasoning and **Qwen2.5-Coder 7B** (local, via Ollama) for the high-frequency iterative loop.

This is not a one-shot code generator. It is a self-healing pipeline that runs until code is provably correct — or explains exactly why it cannot proceed.

---

## Features

- **4 operating modes** — auto-detected from plain English: Greenfield, Feature, Targeted Debug, Full Codebase Audit
- **4-pass verification engine** — Requirements → Logic → Security → Performance
- **Self-healing loop** — writes, tests, reviews, patches, and retries autonomously up to `max_iterations`
- **Full codebase audit** — "debug this" triggers a whole-project scan ordered by dependency graph, repeating until two consecutive clean passes
- **Persistent memory** — ChromaDB-backed preferences, decision log, rejection history, and bug history across sessions
- **Workspace chat** — inspect files, search project memory and ask follow-up questions across model switches
- **Prompt caching** — reuse matching prompt prefixes with Claude and local Qwen
- **Docker sandbox** — generated code runs in an isolated container; host filesystem is never touched
- **Two interfaces** — Rich terminal UI (default) and FastAPI web UI at `localhost:7860` with live SSE streaming
- **Mutation testing** — verifies test suite strength via mutmut (80% kill-ratio threshold enforced)
- **Git auto-commit** — every clean iteration commits with a meaningful message
- **99 tests**

---

## How It Works

```
Editing task (terminal loop or web submission, automatic route)
         │
         ▼
   Intent Parser ──── auto-detects operating mode
         │
         ▼
      Planner ──────── deterministic execution plan
         │
         ▼
    Generator ──────── Claude or Qwen (auto-routed)
         │
         ▼
  Tests + Static Analysis
  (pytest / ruff / mypy / bandit / semgrep)
         │
         ▼
   4-Pass Reviewer
   ├─ Pass 1: Requirements  ◄── Qwen (local)
   ├─ Pass 2: Logic         ◄── Qwen (local)
   ├─ Pass 3: Security      ◄── Claude (cloud)
   └─ Pass 4: Performance   ◄── Claude (cloud)
         │
    All passed?
    YES ──► Package → Git commit → Deliver
         │
        NO
         ▼
   Fixer Node ──── targeted structured patch
         │
   Retry (up to max_iterations)
   Escalate to Claude after repeated failures
```

### Model Routing

The default `auto` route uses Qwen2.5-Coder 7B through Ollama for ordinary chat and generation. It selects Claude when the user's request contains `architecture`, `security`, `audit`, `threat`, `performance review` or `security review`. Filename-like tokens are stripped before matching. Automatic chat retries with Ollama if the Claude call fails.

| Route at loop startup | Chat and generation | Four review passes | Fixes and per-file audit | Escalated fixes and cross-file audit |
|---|---|---|---|---|
| `auto` | Request-based | Ollama for requirements and logic, Claude for security and performance | Ollama | Claude |
| `ollama` | Ollama | Ollama | Ollama | Ollama |
| `claude` | Claude | Claude | Ollama | Claude |

In an open terminal, `route` changes chat, generation and review immediately. The fixer and cross-file auditor keep their startup clients. For an entirely local model workflow, set `agent.generation_route: ollama` in `config.yaml` before launching. Web tasks construct a fresh loop from the tab's settings.

---

## Hardware Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | NVIDIA RTX 4050 6GB VRAM (or equivalent) |
| VRAM usage | ~4.5 GB for Qwen2.5-Coder 7B (Q4 quantized) |
| System RAM | 16 GB recommended |
| Storage | 20 GB free (Ollama model + Docker image + logs) |
| CUDA | 12.x or later |

Ollama serves the configured local model. Claude calls send their prompt context to Anthropic. Dependency lookups send package information to OSV.

---

## Prerequisites

1. **Python 3.11+**

2. **Ollama** — [ollama.com](https://ollama.com)
   ```bash
   ollama pull qwen2.5-coder:7b
   ```

3. **Anthropic API key** for routes that call Claude — [console.anthropic.com](https://console.anthropic.com)
   ```powershell
   # Windows — set for current session
   $env:ANTHROPIC_API_KEY = "sk-ant-..."

   # Or add to your PowerShell profile for persistence
   ```

4. **Docker Desktop** *(optional but strongly recommended)* — for sandboxed code execution

5. **Git**

---

## Installation

```bash
git clone https://github.com/Arjun1653/autonomous-coding-agent.git
cd autonomous-coding-agent
```

Install only what you need:

```bash
# Core — terminal UI only
pip install -e .

# Add web UI (FastAPI + SSE at localhost:7860)
pip install -e ".[web]"

# Add persistent ChromaDB memory
pip install -e ".[memory]"

# Add Docker sandbox SDK
pip install -e ".[sandbox]"

# Add mutation testing (mutmut + pytest-cov)
pip install -e ".[mutation]"

# Install everything
pip install -e ".[all]"
```

---

## Usage

### Start the terminal UI

```bash
python main.py
```

### Start the web UI

```bash
python main.py --interface web
# Opens at http://localhost:7860
```

Open **Settings** to set the maximum iterations and choose automatic routing, local Ollama, or Claude for code generation. **Apply** uses your choices for subsequent tasks in the current project and tab, including after a refresh. Choose **Use defaults** and then **Apply** to restore the server configuration. The selected route also governs review, fix escalation and cross-file auditing for the new task, as shown in Model Routing.

### Full CLI reference

```
python main.py [OPTIONS]

  --version                     Show version and exit
  --config PATH                 Path to config file (default: config.yaml)
  --interface {terminal,web}    Interface to launch (default: terminal)
  --port INT                    Web UI port (default: 7860)
  --host TEXT                   Web UI host (default: 127.0.0.1)
  --project PATH                Project root for indexing (default: .)
  --log-level {DEBUG,INFO,WARNING,ERROR}
```

### Talking to the agent

The terminal indexes the selected project at startup. Ask “Where is model routing implemented?” to inspect the repository using file listing, file reads, text search, project-memory search and Git status. Use `index` to refresh the index after external edits.

For edits, enter `loop add pagination to the users endpoint`. For a full audit, enter `loop debug this`. In the browser, submit the same tasks without the `loop` prefix.

After a terminal loop finishes, ask “Which files changed?” Chat can use its recent loop summaries and tool observations, including observations made before switching providers. `clear` starts a fresh terminal conversation. Persisted project preferences and decisions remain available.

### Terminal commands

| Command | Description |
|---------|-------------|
| `health` | Check the local Ollama model and Claude API key configuration |
| `route` | Display the current route. Set it with `route auto`, `route ollama` or `route claude`. |
| `clear` | Clear the terminal conversation, tool observations and loop summaries. |
| `parse <text>` | Show detected mode and task structure |
| `plan <text>` | Show the deterministic execution plan |
| `index` | Scan and index the current project into memory |
| `checks` | Run all available test and static-analysis tools |
| `review <text>` | Run all 4 review passes on a piece of code |
| `loop <text>` | Run the full agent loop end-to-end |
| `docker` | Show Docker sandbox availability and image status |
| `memory search <query>` | Retrieve matching memory records |
| `reject <approach> \| <reason>` | Store a rejection entry in memory |
| `decide <decision> \| <rationale>` | Log an architectural decision |
| `exit` | Exit |

---

## Configuration

All behaviour is controlled through `config.yaml` — no code changes needed to tune the agent.

| Setting | Default | Description |
|---------|---------|-------------|
| `agent.max_iterations` | `10` | Max fix attempts before escalating to user |
| `agent.generation_route` | `auto` | Default generation routing (`auto`, `ollama`, or `claude`) |
| `agent.audit_clean_passes_required` | `2` | Consecutive clean scans to complete an audit |
| `agent.repeated_fix_escalation_count` | `3` | Failures on the same issue before escalating to Claude |
| `models.local_model` | `qwen2.5-coder:7b` | Ollama model name |
| `models.claude_model` | `claude-sonnet-4-6` | Claude model |
| `models.claude_prompt_caching` | `true` | Enable Anthropic prompt caching for Claude chat and generation |
| `models.ollama_base_url` | `http://localhost:11434` | Ollama server URL |
| `models.ollama_keep_alive` | `10m` | How long Ollama keeps the local model loaded after chat or generation |
| `tools.use_docker_sandbox` | `true` | Run generated code in Docker (strongly recommended) |
| `tools.git_auto_commit` | `true` | Auto-commit each clean iteration |
| `tools.mutation_testing` | `false` | Enable mutation testing (slow — enable when needed) |
| `memory.enabled` | `true` | Enable persistent ChromaDB memory |
| `memory.top_k` | `5` | Memory entries retrieved per task |
| `app.interface` | `terminal` | Default interface |
| `app.log_level` | `INFO` | Logging verbosity |

### Prompt caching

Each request generates a fresh response. Reusing a prompt prefix reduces the work needed to process its input.

- **Claude** uses Anthropic's five-minute cache. Claude Sonnet 4.6 requires a cacheable prefix of at least 1,024 tokens. Cache writes cost more than standard input, and cache reads cost less. Set `models.claude_prompt_caching` to `false` to disable it. [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- **Qwen via Ollama** automatically reuses matching prompt tokens while the model is loaded and the prefix is available. The supplied config requests a 10-minute keep-alive after each chat or generation request. Set `models.ollama_keep_alive` to `null` to use the server setting, or `0` to request immediate unload. [Ollama keep-alive docs](https://docs.ollama.com/faq#how-do-i-keep-a-model-loaded-in-memory-or-make-it-unload-immediately)

Set `app.log_level` to `DEBUG` to see cache metrics in `coding_agent/logs/agent.log`. Claude logs `cache_read_input_tokens` and `cache_creation_input_tokens`. Ollama logs `prompt_eval_cached_count` when available and `prompt_eval_duration_ns` otherwise. [Claude cache metrics](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#tracking-cache-performance) · [Ollama cache metrics](https://docs.ollama.com/api/chat)

---

## Operating Modes

### Greenfield
Builds something new from scratch. Agent plans the architecture, generates code, runs the verification loop, and delivers only when all checks pass.

### Feature
Adds to an existing project. Indexes the codebase first, understands current patterns, generates only what is needed. **Existing tests must still pass** after the addition — regressions are fixed before delivery.

### Targeted Debug
Fixes a specific bug you describe. Reproduces the failure in the Docker sandbox, performs root cause analysis, applies a targeted fix, and adds a regression test so the bug can never silently return.

### Full Audit
Triggered by: `debug this` / `find all bugs` / `audit this` / `check everything`.

In the terminal, run `loop debug this`. In the web UI, enter `debug this`. Each scan reviews indexed files and cross-file interactions. Findings drive targeted patches, followed by a fresh index and scan. Delivery requires passing checks, review, and two consecutive clean scans by default. The final Markdown report records resolved findings and anything still open at the iteration limit.

**Sample audit report:**
```
AUDIT COMPLETE
==============
Files scanned:        47
Issues found:         23
Issues fixed:         23
Issues remaining:     0
Iterations required:  3

Issues by category:
  Runtime errors      6  →  6 fixed
  Logic flaws         4  →  4 fixed
  Security            5  →  5 fixed
  Performance         3  →  3 fixed
  Structural          5  →  5 fixed
```

---

## 4-Pass Verification Engine

Every piece of code — written, fixed, or modified — goes through four independent review passes. A single failure in any pass sends the code back for targeted fixing.

| Pass | Focus | Model in automatic routing |
|------|-------|-------|
| 1 — Requirements | Does the code do exactly what was asked? | Qwen (local) |
| 2 — Logic & Control Flow | Can every branch be traced to a valid outcome? | Qwen (local) |
| 3 — Security & Safety | Could this be exploited or crash in production? | Claude |
| 4 — Performance & Robustness | Will this hold up under real-world load? | Claude |

Static analysis tools (ruff, mypy, bandit, semgrep for Python; eslint, tsc for JS/TS) run alongside every pass and feed their output as additional context.

---

## Memory System

The terminal and web UI use the resolved project folder to select a ChromaDB collection. Reopening the same folder with the same memory database restores its records. Two folders with the same name have separate collections. Moving a project to another path starts a fresh collection.

Older installations keep their unscoped records in the `project_memory` collection. Those records have no reliable project assignment, so project sessions start with fresh memory after the upgrade. With the in-memory fallback, records last for the terminal session or the lifetime of the web app.

| Memory Type | What is stored |
|-------------|----------------|
| Preferences | Languages, libraries, naming conventions, code style |
| Decision log | Why each architectural choice was made |
| Rejection memory | Approaches you said no to, with reason |
| Bug history | Every bug found and how it was fixed |
| Project structure | File layout, module names, existing functions |

A preference or decision stated in session 1 is automatically applied in session 2 without being re-stated.

---

## Security & Safety Design

- Generated code runs inside a **Docker container** — `--network=none`, `--memory=512m`, `--cpus=1`
- Structured patches only support `create`, `replace`, and `append` — no delete or move without explicit review
- `WorkspaceEditor` resolves structured patch targets against the configured project root
- Bandit + Semgrep run on every code output as part of Pass 3 before delivery

---

## Project Structure

```
autonomous-coding-agent/
├── main.py                          Entry point — argparse CLI
├── config.yaml                      All settings
├── pyproject.toml                   Package definition + optional extras
│
├── coding_agent/
│   ├── config.py                    Typed config loader (Pydantic)
│   ├── logging_setup.py
│   │
│   ├── interface/
│   │   ├── terminal_ui.py           Rich terminal chat interface
│   │   └── web_ui.py                FastAPI + SSE web UI at localhost:7860
│   │
│   ├── orchestrator/
│   │   ├── graph.py                 AgentLoop orchestrator
│   │   ├── router.py                Provider selection and automatic chat fallback
│   │   ├── chat_agent.py            Read-only tool calls for terminal chat
│   │   ├── session_context.py       Conversation, tool observations and loop summaries
│   │   ├── state.py                 AgentState, TaskSpec, OperatingMode
│   │   ├── intent_parser.py         Mode detection from natural language
│   │   └── iteration_logger.py      JSONL session event logging
│   │
│   ├── nodes/
│   │   ├── parser.py                Requirements parser node
│   │   ├── planner.py               Execution planner node
│   │   ├── generator.py             Code generation node
│   │   ├── reviewer.py              4-pass verification engine
│   │   ├── auditor.py               Whole-codebase audit node
│   │   ├── fixer.py                 Targeted fix generator
│   │   ├── tester.py                Test runner + static analysis node
│   │   └── deliverer.py             Final packaging node
│   │
│   ├── memory/
│   │   ├── chroma_store.py          ChromaDB with in-memory fallback
│   │   ├── preferences.py           LLM-extracted preference memory
│   │   ├── decision_log.py          Architectural decision recording
│   │   ├── context_injector.py      Memory → prompt context injection
│   │   └── project_index.py         Codebase indexer + dependency graph
│   │
│   └── tools/
│       ├── model_clients.py         Ollama and Claude generation and chat adapters
│       ├── workspace_tools.py       File, text search, Git and memory inspection
│       ├── command_runner.py        Shell command runner
│       ├── patch_manager.py         Structured JSON patch applier
│       ├── git_manager.py           Git auto-commit helper
│       ├── test_runner.py           pytest / npm test wrapper
│       ├── static_analysis.py       ruff / mypy / bandit / semgrep wrappers
│       ├── docker_runner.py         Docker sandbox with graceful fallback
│       ├── mutation_runner.py       mutmut + pytest-cov runners
│       └── dependency_graph.py      Import graph builder (AST-based)
│
├── sandbox/
│   └── Dockerfile                   Python 3.11-slim, non-root agent user
│
└── tests/                           Test suite — run with pytest
```

---

## Running Tests

```bash
python -m pip install -e ".[dev,web]"
python -m pytest tests/ -v
```

If `python` is not on your PATH (Windows), use the full path:

```powershell
C:\Users\<you>\AppData\Local\Programs\Python\Python311\python.exe -m pytest tests/ -v
```

Expected with web test dependencies installed: **93 passed**, with one existing collection warning.

---

## Roadmap

All 16 phases of the original SRS are implemented and tested.

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Project scaffold, config, logging, terminal UI | Done |
| 1 | Ollama + Claude clients, health checks, routing | Done |
| 2 | OperatingMode, TaskSpec, intent parser | Done |
| 3 | Project indexer, AST extraction, dependency graph, ChromaDB | Done |
| 4 | Command runner, workspace editor, Git manager, planner | Done |
| 5 | Test runner, static analysis (ruff/mypy/bandit/semgrep/eslint) | Done |
| 6 | 4-pass reviewer with strict JSON contract | Done |
| 7 | AgentLoop orchestrator, IterationLogger, fixer, deliverer | Done |
| 8 | Structured JSON patch schema — create/replace/append only | Done |
| 9 | Full self-healing loop — re-check after patch, retry cap, escalation, Git commit | Done |
| 10 | AuditorNode — whole-codebase audit, dependency-aware order, Markdown report | Done |
| 11 | PreferenceMemory, DecisionLog, ContextInjector — persistent cross-session memory | Done |
| 12 | FastAPI web UI with SSE streaming, dark-mode chat, diff panel | Done |
| 13 | Docker sandbox — network isolation, memory cap, graceful fallback | Done |
| 14 | MutationRunner + CoverageRunner — test suite strength verification | Done |
| 15 | argparse CLI, optional dependency groups, terminal docker/memory/reject/decide commands | Done |

### Dependency advisory checks

Before writing a generated patch or a fix, the agent compares the current and proposed dependency declarations. It queries OSV for added packages and changed versions. A match on an exact version blocks the entire patch and sends the advisory IDs to the fixer. If the lookup fails, the agent reports the incomplete check and can retry. [OSV batch API](https://google.github.io/osv.dev/post-v1-querybatch/)

Coverage includes pip requirements files, Python project and build dependencies in `pyproject.toml`, npm dependency groups in `package.json`, and versions introduced in uv, Poetry, npm and npm shrinkwrap lockfiles. The query sends package names, ecosystems and exact versions when available. For ranges and tags, package-level matches appear in the task result for review. Local and direct references are reported as unverified. This check covers changed declarations and lockfile entries. It does not resolve or install packages.
