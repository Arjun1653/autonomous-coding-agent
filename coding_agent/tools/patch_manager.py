from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class FileOperationType(StrEnum):
    CREATE = "create"
    REPLACE = "replace"
    APPEND = "append"


@dataclass(frozen=True)
class FileOperation:
    operation: FileOperationType
    path: Path
    content: str


@dataclass(frozen=True)
class FileChangeResult:
    path: Path
    operation: FileOperationType
    changed: bool
    message: str


class WorkspaceEditor:
    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root).resolve()

    def apply_operations(self, operations: list[FileOperation]) -> list[FileChangeResult]:
        return [self.apply_operation(operation) for operation in operations]

    def apply_operation(self, operation: FileOperation) -> FileChangeResult:
        target = self._resolve_safe_path(operation.path)

        if operation.operation == FileOperationType.CREATE:
            if target.exists():
                return FileChangeResult(
                    path=target,
                    operation=operation.operation,
                    changed=False,
                    message="File already exists; create skipped",
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(operation.content, encoding="utf-8")
            return FileChangeResult(target, operation.operation, True, "File created")

        if operation.operation == FileOperationType.REPLACE:
            target.parent.mkdir(parents=True, exist_ok=True)
            before = target.read_text(encoding="utf-8") if target.exists() else None
            if before == operation.content:
                return FileChangeResult(target, operation.operation, False, "Content unchanged")
            target.write_text(operation.content, encoding="utf-8")
            return FileChangeResult(target, operation.operation, True, "File replaced")

        if operation.operation == FileOperationType.APPEND:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.write(operation.content)
            return FileChangeResult(target, operation.operation, True, "Content appended")

        raise ValueError(f"Unsupported operation: {operation.operation}")

    def read_text(self, path: str | Path) -> str:
        target = self._resolve_safe_path(Path(path))
        return target.read_text(encoding="utf-8")

    def _resolve_safe_path(self, path: str | Path) -> Path:
        path = Path(path)
        target = path if path.is_absolute() else self.project_root / path
        resolved = target.resolve()
        if not resolved.is_relative_to(self.project_root):
            raise ValueError(f"Refusing to access path outside project root: {path}")
        return resolved

