# Autonomous Coding Agent

Autonomous Coding Agent is a Python tool for inspecting repositories, making code changes, and running tests and review checks. It has a terminal interface and a browser UI. By default, routine requests use Qwen2.5-Coder 7B through Ollama, and selected requests use Claude through the Anthropic API.

---

## How It Works

Terminal chat can inspect files and project history. Start an editing task with `loop` in the terminal or submit it in the browser. The editing loop plans the task, applies a patch, then runs available tests, static analysis, and model review. If a check fails, the loop can try a targeted fix up to the configured iteration limit. When `tools.git_auto_commit` is enabled, the loop attempts a Git commit after checks pass.

### Model Routing

The default `auto` route uses Qwen2.5-Coder 7B through Ollama for ordinary chat and generation. It selects Claude when the user's request contains `architecture`, `security`, `audit`, `threat`, `performance review` or `security review`. Filename-like tokens are stripped before matching. Automatic chat retries with Ollama if the Claude call fails.

| Route at loop startup | Chat and generation | Four review passes | Fixes and per-file audit | Escalated fixes and cross-file audit |
|---|---|---|---|---|
| `auto` | Request-based | Ollama for requirements and logic, Claude for security and performance | Ollama | Claude |
| `ollama` | Ollama | Ollama | Ollama | Ollama |
| `claude` | Claude | Claude | Ollama | Claude |

In an open terminal, `route` changes chat, generation and review immediately. The fixer and cross-file auditor keep their startup clients. For an entirely local model workflow, set `agent.generation_route: ollama` in `config.yaml` before launching. Web tasks construct a fresh loop from the tab's settings.

---

## Prerequisites

1. **Python 3.11+**

2. **Ollama** — [ollama.com](https://ollama.com)
   ```bash
   ollama pull qwen2.5-coder:7b
   ```

3. **Anthropic API key** for routes that call Claude — [console.anthropic.com](https://console.anthropic.com)
   ```powershell
   $env:ANTHROPIC_API_KEY = "sk-ant-..."
   ```

4. **Docker** *(optional)* for the sandbox helper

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

In the browser, open **Settings** to change the iteration limit or [model route](#model-routing). **Apply** saves your choices for later tasks in that project and tab, including after a refresh. Choose **Use defaults**, then **Apply**, to restore the server settings for the tab.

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

Edit `config.yaml` to change these defaults.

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
| `tools.git_auto_commit` | `true` | Commit passing changes |
| `tools.mutation_testing` | `false` | Run mutation and coverage checks |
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

The task description determines the mode.

| Mode | Example request |
|------|-----------------|
| Greenfield | Build a new command-line tool to convert CSV to JSON |
| Feature | Add pagination to the users endpoint |
| Targeted debug | Fix the error when a CSV contains an empty column name |
| Full audit | Audit this project |

A full audit scans indexed files and checks for issues across files. After a fix, the agent reindexes the workspace and scans again. A successful audit requires passing checks and, by default, two consecutive clean scans. The Markdown report lists resolved and outstanding findings.

---

## Code Review

| Pass | Focus | Model in automatic routing |
|------|-------|-------|
| 1 | Requirements and edge cases | Qwen (local) |
| 2 | Logic and control flow | Qwen (local) |
| 3 | Security and safety | Claude |
| 4 | Performance and robustness | Claude |

The reviewer receives output from the tests and static analysis tools available in the workspace. Supported tools include Ruff, mypy, Bandit, Semgrep, ESLint, and TypeScript's `tsc`.

---

## Memory System

The terminal and web UI use the resolved project folder to select a ChromaDB collection. Reopening the same folder with the same memory database restores its records. Two folders with the same name have separate collections. Moving a project to another path starts a fresh collection.

Older installations keep their unscoped records in the `project_memory` collection. Those records have no reliable project assignment, so project sessions start with fresh memory after the upgrade. With the in-memory fallback, records last for the terminal session or the lifetime of the web app.

| Memory Type | What is stored |
|-------------|----------------|
| Preferences | Languages, libraries, naming conventions, code style |
| Decision log | Why each architectural choice was made |
| Rejection memory | Approaches you said no to, with reason |
| Bug history | Recorded bugs and fixes |
| Project structure | File layout, module names, existing functions |

---

## Workspace and Sandbox

Structured patches can create, replace, and append to files within the selected project. The editing loop runs tests and static analysis against the local workspace. The optional Docker helper can run pytest with a read-only project mount, networking disabled, a 512 MB memory limit, and one CPU.

Claude requests send prompt context to Anthropic. Dependency checks send package names and available versions to OSV.

### Dependency advisory checks

Before writing a generated patch or a fix, the agent compares the current and proposed dependency declarations. It queries OSV for added packages and changed versions. A match on an exact version blocks the entire patch and sends the advisory IDs to the fixer. If the lookup fails, the agent reports the incomplete check and can retry. [OSV batch API](https://google.github.io/osv.dev/post-v1-querybatch/)

Coverage includes pip requirements files, Python project and build dependencies in `pyproject.toml`, npm dependency groups in `package.json`, and versions introduced in uv, Poetry, npm and npm shrinkwrap lockfiles. The query sends package names, ecosystems and exact versions when available. For ranges and tags, package-level matches appear in the task result for review. Local and direct references are reported as unverified. This check covers changed declarations and lockfile entries. It does not resolve or install packages.

---

## Project Structure

- CLI entry point and defaults. [main.py](main.py) · [config.yaml](config.yaml)
- Terminal and web interfaces. [interface](coding_agent/interface/)
- Chat, model routing, and the editing loop. [orchestrator](coding_agent/orchestrator/)
- Generation, review, fixes, and audits. [nodes](coding_agent/nodes/)
- Project indexing and persistent memory. [memory](coding_agent/memory/)
- Model adapters, patching, and verification tools. [tools](coding_agent/tools/)

---

## Running Tests

```bash
python -m pip install -e ".[dev,web]"
python -m pytest tests/ -v
```
