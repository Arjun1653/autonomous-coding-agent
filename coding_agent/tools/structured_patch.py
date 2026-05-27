from __future__ import annotations

import difflib
import json
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from coding_agent.tools.patch_manager import (
    FileChangeResult,
    FileOperation,
    FileOperationType,
    WorkspaceEditor,
)


class StructuredPatchError(ValueError):
    pass


class PatchOperationPayload(BaseModel):
    operation: FileOperationType
    path: str
    content: str

    @field_validator("path")
    @classmethod
    def path_must_be_relative(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute():
            raise ValueError("Patch paths must be relative to the project root")
        if ".." in path.parts:
            raise ValueError("Patch paths may not contain parent directory segments")
        if not value.strip():
            raise ValueError("Patch path may not be empty")
        return value


class StructuredPatchPayload(BaseModel):
    summary: str = ""
    operations: list[PatchOperationPayload] = Field(default_factory=list)

    @field_validator("operations")
    @classmethod
    def operations_must_not_be_empty(cls, value: list[PatchOperationPayload]):
        if not value:
            raise ValueError("Patch must include at least one operation")
        return value


class PatchPreview(BaseModel):
    path: str
    operation: FileOperationType
    diff: str


class StructuredPatchResult(BaseModel):
    summary: str
    previews: list[PatchPreview]
    changes: list[str]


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
        previews: list[PatchPreview] = []
        for operation in patch.operations:
            before = self._read_existing(operation.path)
            after = self._after_content(before, operation)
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
                    path=operation.path,
                    operation=operation.operation,
                    diff=diff,
                )
            )
        return previews

    def apply(self, patch: StructuredPatchPayload) -> StructuredPatchResult:
        previews = self.preview(patch)
        file_operations = [
            FileOperation(
                operation=operation.operation,
                path=Path(operation.path),
                content=operation.content,
            )
            for operation in patch.operations
        ]
        changes = self.editor.apply_operations(file_operations)
        return StructuredPatchResult(
            summary=patch.summary,
            previews=previews,
            changes=[self._change_text(change) for change in changes],
        )

    def parse_preview_apply(self, model_output: str) -> StructuredPatchResult:
        patch = self.parse(model_output)
        return self.apply(patch)

    def collect_changed_files(self, result: StructuredPatchResult) -> dict[str, str]:
        changed: dict[str, str] = {}
        for preview in result.previews:
            try:
                changed[preview.path] = self.editor.read_text(preview.path)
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

    def _read_existing(self, path: str) -> str:
        try:
            return self.editor.read_text(path)
        except FileNotFoundError:
            return ""

    def _after_content(self, before: str, operation: PatchOperationPayload) -> str:
        if operation.operation in {FileOperationType.CREATE, FileOperationType.REPLACE}:
            return operation.content
        if operation.operation == FileOperationType.APPEND:
            return before + operation.content
        raise StructuredPatchError(f"Unsupported operation: {operation.operation}")

    def _change_text(self, change: FileChangeResult) -> str:
        return f"{change.operation.value} {change.path}: changed={change.changed} {change.message}"

