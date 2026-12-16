from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from coding_agent.config import ProjectIndexConfig


LANGUAGE_BY_EXTENSION = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sql": "sql",
    ".sh": "shell",
    ".ps1": "powershell",
    ".bat": "batch",
    ".cmd": "batch",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".ini": "ini",
    ".cfg": "ini",
    ".env": "env",
    ".csv": "csv",
    ".md": "markdown",
    ".txt": "text",
}

EXTENSIONLESS_TEXT_NAMES = {"readme", "makefile", "dockerfile", "procfile", "license"}
_PREVIEW_CHAR_LIMIT = 500


@dataclass(frozen=True)
class IndexedFile:
    path: Path
    relative_path: Path
    language: str
    size_bytes: int
    imports: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    preview: str = ""


@dataclass(frozen=True)
class ProjectIndex:
    root: Path
    files: list[IndexedFile]

    @property
    def languages(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for indexed_file in self.files:
            counts[indexed_file.language] = counts.get(indexed_file.language, 0) + 1
        return counts


class ProjectIndexer:
    def __init__(self, config: ProjectIndexConfig) -> None:
        self.config = config
        self.include_extensions = set(config.include_extensions)
        self.ignore_dirs = set(config.ignore_dirs)

    def build(self, root: str | Path) -> ProjectIndex:
        project_root = Path(root).resolve()
        files: list[IndexedFile] = []

        for path in project_root.rglob("*"):
            if not path.is_file():
                continue
            if self._is_ignored(path, project_root):
                continue
            if self.include_extensions and not self._is_included(path):
                continue

            stat = path.stat()
            if stat.st_size > self.config.max_file_bytes:
                continue

            files.append(self._index_file(path, project_root, stat.st_size))

        return ProjectIndex(root=project_root, files=sorted(files, key=lambda item: item.relative_path.as_posix()))

    def _is_included(self, path: Path) -> bool:
        if path.suffix.lower() in self.include_extensions:
            return True
        return path.name.lower() in EXTENSIONLESS_TEXT_NAMES

    def _is_ignored(self, path: Path, project_root: Path) -> bool:
        relative_parts = path.relative_to(project_root).parts
        return any(part in self.ignore_dirs for part in relative_parts)

    def _index_file(self, path: Path, project_root: Path, size_bytes: int) -> IndexedFile:
        language = LANGUAGE_BY_EXTENSION.get(path.suffix.lower(), "unknown")
        if language == "unknown" and path.name.lower() in EXTENSIONLESS_TEXT_NAMES:
            language = "text"
        imports: list[str] = []
        symbols: list[str] = []

        if language == "python":
            imports, symbols = self._index_python(path)
        elif language in {"javascript", "typescript"}:
            imports = self._index_js_like(path)
        preview = self._extract_preview(path)

        return IndexedFile(
            path=path,
            relative_path=path.relative_to(project_root),
            language=language,
            size_bytes=size_bytes,
            imports=imports,
            symbols=symbols,
            preview=preview,
        )

    def _extract_preview(self, path: Path) -> str:
        try:
            raw = path.read_bytes()[:4096]
        except OSError:
            return ""
        if b"\x00" in raw:
            return ""
        text = raw.decode("utf-8", errors="replace")
        compact = " ".join(line.strip() for line in text.splitlines() if line.strip())
        return compact[:_PREVIEW_CHAR_LIMIT]

    def _index_python(self, path: Path) -> tuple[list[str], list[str]]:
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, SyntaxError, UnicodeDecodeError):
            return [], []

        imports: list[str] = []
        symbols: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.append(node.name)
        return sorted(set(imports)), sorted(set(symbols))

    def _index_js_like(self, path: Path) -> list[str]:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []

        imports: list[str] = []
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("import ") and " from " in stripped:
                imports.append(stripped.rsplit(" from ", 1)[-1].strip(" ;'\""))
            elif stripped.startswith("const ") and "require(" in stripped:
                imports.append(stripped.split("require(", 1)[-1].split(")", 1)[0].strip("'\""))
        return sorted(set(imports))

