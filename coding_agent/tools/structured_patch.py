from __future__ import annotations

import difflib
import json
from collections import Counter
from pathlib import Path, PureWindowsPath
from threading import Lock

from pydantic import BaseModel, Field, ValidationError, field_validator

from coding_agent.tools.dep_auditor import DependencyAuditError, audit_dependencies, is_dependency_file
from coding_agent.tools.patch_manager import (
    FileChangeResult,
    FileOperation,
    FileOperationType,
    WorkspaceEditor,
)


class StructuredPatchError(ValueError):
    pass


_write_lock = Lock()


class PatchOperationPayload(BaseModel):
    operation: FileOperationType
    path: str
    content: str

    @field_validator("path")
    @classmethod
    def path_must_be_relative(cls, value: str) -> str:
        path = Path(value)
        windows = PureWindowsPath(value)
        if path.is_absolute() or windows.drive or windows.root:
            raise ValueError("Patch paths must be relative to the project root")
        if ".." in path.parts or ".." in windows.parts:
            raise ValueError("Patch paths may not contain parent directory segments")
        if not value.strip():
            raise ValueError("Patch path may not be empty")
        return value


class StructuredPatchPayload(BaseModel):
    summary: str = ""
    operations: list[PatchOperationPayload] = Field(min_length=1)


class PatchPreview(BaseModel):
    path: str
    operation: FileOperationType
    diff: str


class StructuredPatchResult(BaseModel):
    summary: str
    previews: list[PatchPreview]
    changes: list[str]
    dependency_notes: list[str] = Field(default_factory=list)
    changed_paths: list[str] = Field(default_factory=list)
    original_contents: dict[str, str | None] = Field(default_factory=dict, exclude=True)


class StructuredPatchApplier:
    def __init__(
        self,
        project_root: str | Path,
        max_operations: int = 20,
        max_total_bytes: int = 500_000,
    ) -> None:
        self.editor = WorkspaceEditor(project_root)
        self.max_operations = max_operations
        self.max_total_bytes = max_total_bytes

    def parse(self, model_output: str) -> StructuredPatchPayload:
        try:
            payload = self._extract_json(model_output)
            patch = StructuredPatchPayload.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise StructuredPatchError(f"Invalid structured patch: {exc}") from exc

        if len(patch.operations) > self.max_operations:
            raise StructuredPatchError(
                f"Patch has {len(patch.operations)} operations; max is {self.max_operations}"
            )
        total_bytes = sum(len(operation.content.encode("utf-8")) for operation in patch.operations)
        if total_bytes > self.max_total_bytes:
            raise StructuredPatchError(
                f"Patch writes {total_bytes} bytes; max is {self.max_total_bytes}"
            )
        return patch

    def preview(self, patch: StructuredPatchPayload) -> list[PatchPreview]:
        previews, _ = self._simulate(patch)
        return previews

    def proposed_files(self, patch: StructuredPatchPayload) -> dict[str, str]:
        _, files = self._simulate(patch)
        return {path.as_posix(): after for path, (before, after) in files.items() if before != after}

    def _simulate(self, patch: StructuredPatchPayload) -> tuple[list[PatchPreview], dict[Path, tuple[str | None, str]]]:
        previews: list[PatchPreview] = []
        files: dict[Path, tuple[str | None, str]] = {}
        for operation in patch.operations:
            path = self.editor.resolve_path(operation.path)
            relative = path.relative_to(self.editor.project_root)
            if not relative.parts or any(part.casefold() == ".git" for part in relative.parts):
                raise StructuredPatchError(f"Patch path cannot modify Git metadata: {operation.path}")
            if relative in files:
                original, before = files[relative]
                exists = True
            else:
                original = self._read_existing(relative)
                exists = original is not None
                before = original or ""
            after = self._after_content(before, operation)
            if exists and operation.operation == FileOperationType.CREATE:
                after = before
            files[relative] = (original, after)
            diff = "\n".join(
                difflib.unified_diff(
                    before.splitlines(),
                    after.splitlines(),
                    fromfile=f"a/{operation.path}",
                    tofile=f"b/{operation.path}",
                    lineterm="",
                )
            )
            previews.append(
                PatchPreview(
                    path=relative.as_posix(),
                    operation=operation.operation,
                    diff=diff,
                )
            )
        return previews, files

    def apply(self, patch: StructuredPatchPayload) -> StructuredPatchResult:
        previews, files = self._simulate(patch)
        paths = [Path(preview.path) for preview in previews]
        manifest_paths = {path: path for path in files if is_dependency_file(path)}
        for op, target in zip(patch.operations, paths, strict=True):
            declared = Path(op.path)
            if is_dependency_file(declared):
                manifest_paths[declared] = target
        manifests = {target: files[target] for target in manifest_paths.values()}
        notes = audit_dependencies({name: files[target] for name, target in manifest_paths.items()})
        counts = Counter(paths)
        file_operations = []
        combined = set()
        for path, op in zip(paths, patch.operations, strict=True):
            if path in manifests and counts[path] > 1:
                # Write only the checked final manifest, even for a sequence of appends.
                if path in combined:
                    continue
                combined.add(path)
                before, after = manifests[path]
                kind = FileOperationType.CREATE if before is None else FileOperationType.REPLACE
                file_operations.append(FileOperation(kind, path, after))
            else:
                file_operations.append(FileOperation(op.operation, path, op.content))
        with _write_lock:
            for path, (before, _) in files.items():
                if self._read_existing(path) != before:
                    issue = f"{path} changed during patch preparation. Retry with the current file."
                    if path in manifests:
                        raise DependencyAuditError(issue)
                    raise StructuredPatchError(issue)
            changes = []
            originals: dict[Path, bytes | None] = {}
            try:
                for operation in file_operations:
                    target = self.editor.resolve_path(operation.path)
                    if target not in originals:
                        originals[target] = target.read_bytes() if target.exists() else None
                    changes.append(self.editor.apply_operation(operation))
            except (OSError, ValueError):
                for target, original in reversed(originals.items()):
                    if original is None:
                        target.unlink(missing_ok=True)
                    else:
                        target.write_bytes(original)
                raise
        return StructuredPatchResult(
            summary=patch.summary,
            previews=previews,
            changes=[self._change_text(change) for change in changes],
            dependency_notes=notes,
            changed_paths=list(dict.fromkeys(
                path.as_posix() for path, (before, after) in files.items() if before != after
            )),
            original_contents={path.as_posix(): before for path, (before, after) in files.items() if before != after},
        )

    def parse_preview_apply(self, model_output: str) -> StructuredPatchResult:
        patch = self.parse(model_output)
        return self.apply(patch)

    def collect_changed_files(self, result: StructuredPatchResult) -> dict[str, str]:
        changed: dict[str, str] = {}
        for path in result.changed_paths:
            try:
                changed[path] = self.editor.read_text(path)
            except OSError:
                continue
        return changed

    def _extract_json(self, content: str) -> dict:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            if stripped.lower().startswith("json"):
                stripped = stripped[4:].strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError("No JSON object found")
        return json.loads(stripped[start : end + 1])

    def _read_existing(self, path: Path) -> str | None:
        try:
            return self.editor.read_text(path)
        except FileNotFoundError:
            return None

    def _after_content(self, before: str, operation: PatchOperationPayload) -> str:
        if operation.operation in {FileOperationType.CREATE, FileOperationType.REPLACE}:
            return operation.content
        if operation.operation == FileOperationType.APPEND:
            return before + operation.content
        raise StructuredPatchError(f"Unsupported operation: {operation.operation}")

    def _change_text(self, change: FileChangeResult) -> str:
        return f"{change.operation.value} {change.path}: changed={change.changed} {change.message}"

