from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.memory.project_index import ProjectIndex
from coding_agent.tools.git_manager import GitManager

DEFAULT_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".chroma",
}

_MAX_TOOL_OUTPUT_CHARS = 12_000


def _truncate(text: str, limit: int = _MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def build_repo_map(
    project_root: Path,
    ignore_dirs: set[str] | None = None,
    index: ProjectIndex | None = None,
    max_entries: int = 80,
) -> str:
    """Build a concise workspace overview for chat system prompts."""
    root = project_root.resolve()
    ignored = ignore_dirs if ignore_dirs is not None else DEFAULT_IGNORED_DIRS

    lines = [f"Project folder: {root.name}", f"Project path: {root}"]
    if not root.exists():
        lines.append("Status: directory does not exist")
        return "\n".join(lines)

    top_dirs: list[str] = []
    top_files: list[str] = []
    try:
        for entry in sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if entry.name in ignored:
                continue
            if entry.is_dir():
                top_dirs.append(f"{entry.name}/")
            else:
                top_files.append(entry.name)
    except OSError as exc:
        lines.append(f"Directory listing error: {exc}")
        return "\n".join(lines)

    if top_dirs or top_files:
        preview_items = (top_dirs + top_files)[:40]
        lines.append("Top-level entries: " + ", ".join(preview_items))
        if len(top_dirs) + len(top_files) > 40:
            lines.append(f"(+{len(top_dirs) + len(top_files) - 40} more top-level entries)")
    else:
        lines.append("Top-level entries: (empty directory)")

    if index is not None:
        langs = ", ".join(f"{lang}: {count}" for lang, count in sorted(index.languages.items()))
        lines.append(f"Indexed files: {len(index.files)}" + (f" ({langs})" if langs else ""))
        sample_paths = [f.relative_path.as_posix() for f in index.files[:max_entries]]
        if sample_paths:
            lines.append("Sample project files:\n- " + "\n- ".join(sample_paths))
            if len(index.files) > max_entries:
                lines.append(f"... (+{len(index.files) - max_entries} more files; use list_files to browse)")

    return "\n".join(lines)


class WorkspaceToolkit:
    """Read-only workspace inspection tools scoped strictly to project_root."""

    def __init__(
        self,
        project_root: str | Path,
        memory_store: ChromaStore | None = None,
        ignore_dirs: set[str] | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.memory_store = memory_store
        self.ignore_dirs = set(ignore_dirs) if ignore_dirs is not None else set(DEFAULT_IGNORED_DIRS)
        self.git = GitManager(self.project_root)

    def schemas(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "name": "list_files",
                "description": (
                    "List files and directories inside the current project folder. "
                    "Use '.' for the project root or a relative subdirectory path."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative directory path (default '.')"},
                        "max_depth": {"type": "integer", "description": "Max traversal depth (default 3)"},
                        "max_entries": {"type": "integer", "description": "Max entries to return (default 150)"},
                    },
                },
            },
            {
                "name": "read_file",
                "description": "Read a text file from the project folder with optional line range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path inside the project"},
                        "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                        "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "search_files",
                "description": "Search for a text string (case-insensitive) across files in the project.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Text to search for"},
                        "path": {"type": "string", "description": "Relative subdirectory or file (default '.')"},
                        "max_results": {"type": "integer", "description": "Maximum matching lines (default 40)"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "git_status",
                "description": "Check git repository status and recent commits in the project folder.",
                "parameters": {"type": "object", "properties": {}},
            },
        ]
        if self.memory_store is not None:
            tools.append(
                {
                    "name": "search_memory",
                    "description": "Search indexed project files, past decisions, preferences, and bug history.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"},
                            "top_k": {"type": "integer", "description": "Max records to return (default 5)"},
                        },
                        "required": ["query"],
                    },
                }
            )
        return tools

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        args = arguments or {}
        try:
            if name == "list_files":
                return self.list_files(
                    path=str(args.get("path", ".")),
                    max_depth=int(args.get("max_depth", 3)),
                    max_entries=int(args.get("max_entries", 150)),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(args.get("path", "")),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 200)),
                )
            if name == "search_files":
                return self.search_files(
                    query=str(args.get("query", "")),
                    path=str(args.get("path", ".")),
                    max_results=int(args.get("max_results", 40)),
                )
            if name == "git_status":
                return self.git_status()
            if name == "search_memory":
                return self.search_memory(
                    query=str(args.get("query", "")),
                    top_k=int(args.get("top_k", 5)),
                )
            return json.dumps({"error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    def _resolve_safe(self, raw_path: str) -> Path:
        candidate = (self.project_root / raw_path).resolve() if not Path(raw_path).is_absolute() else Path(raw_path).resolve()
        try:
            candidate.relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(f"Path '{raw_path}' is outside project root '{self.project_root}'") from exc
        return candidate

    def _is_ignored(self, path: Path) -> bool:
        try:
            parts = path.relative_to(self.project_root).parts
        except ValueError:
            return True
        return any(part in self.ignore_dirs for part in parts)

    def list_files(self, path: str = ".", max_depth: int = 3, max_entries: int = 150) -> str:
        target = self._resolve_safe(path or ".")
        if not target.exists():
            return f"Path does not exist: {path}"
        if target.is_file():
            return target.relative_to(self.project_root).as_posix()

        max_depth = max(1, min(max_depth, 8))
        max_entries = max(1, min(max_entries, 500))
        entries: list[str] = []

        def walk(current: Path, depth: int) -> None:
            if len(entries) >= max_entries or depth > max_depth:
                return
            try:
                children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for child in children:
                if len(entries) >= max_entries:
                    return
                if self._is_ignored(child):
                    continue
                rel = child.relative_to(self.project_root).as_posix()
                if child.is_dir():
                    entries.append(f"{rel}/")
                    walk(child, depth + 1)
                else:
                    try:
                        size = child.stat().st_size
                        entries.append(f"{rel} ({size} B)")
                    except OSError:
                        entries.append(rel)

        walk(target, 1)
        if not entries:
            return f"(empty directory: {path})"
        note = ""
        if len(entries) >= max_entries:
            note = f"\n... [limit of {max_entries} entries reached]"
        return _truncate("\n".join(entries) + note)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        if not path:
            raise ValueError("path is required")
        target = self._resolve_safe(path)
        if not target.exists():
            return f"File not found: {path}"
        if target.is_dir():
            return f"'{path}' is a directory. Use list_files instead."

        raw = target.read_bytes()
        if b"\x00" in raw[:4096]:
            return f"Binary file ({len(raw)} bytes): {path}"

        lines = raw.decode("utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, start_line)
        end = min(total, max(start, end_line))
        selected = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"File: {target.relative_to(self.project_root).as_posix()} (lines {start}-{end} of {total})"
        return _truncate(header + "\n" + "\n".join(selected))

    def search_files(self, query: str, path: str = ".", max_results: int = 40) -> str:
        if not query:
            raise ValueError("query is required")
        target = self._resolve_safe(path or ".")
        if not target.exists():
            return f"Path does not exist: {path}"

        needle = query.lower()
        max_results = max(1, min(max_results, 100))
        matches: list[str] = []

        candidates = [target] if target.is_file() else sorted(target.rglob("*"))
        for file_path in candidates:
            if len(matches) >= max_results:
                break
            if not file_path.is_file() or self._is_ignored(file_path):
                continue
            try:
                raw = file_path.read_bytes()
            except OSError:
                continue
            if len(raw) > 512_000 or b"\x00" in raw[:2048]:
                continue
            rel = file_path.relative_to(self.project_root).as_posix()
            for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), start=1):
                if needle in line.lower():
                    matches.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                    if len(matches) >= max_results:
                        break

        if not matches:
            return f"No matches found for '{query}'."
        return _truncate("\n".join(matches))

    def git_status(self) -> str:
        if not self.git.is_repo():
            return "Not a Git repository."
        status = self.git.status_short()
        log = self.git.runner.run(["git", "log", "-n", "5", "--oneline"], self.project_root, 10)
        parts = [f"git status:\n{status.stdout.strip() or '(clean working tree)'}"]
        if log.passed and log.stdout.strip():
            parts.append(f"recent commits:\n{log.stdout.strip()}")
        return "\n\n".join(parts)

    def search_memory(self, query: str, top_k: int = 5) -> str:
        if self.memory_store is None:
            return "Memory store is not configured."
        records = self.memory_store.search(query, top_k=top_k)
        if not records:
            return "No matching memory records."
        return _truncate("\n".join(f"[{r.metadata.get('type', '?')}] {r.text}" for r in records))
