from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class OperatingMode(StrEnum):
    GREENFIELD = "greenfield"
    FEATURE = "feature"
    TARGETED_DEBUG = "targeted_debug"
    FULL_AUDIT = "full_audit"


class TaskSpec(BaseModel):
    raw_input: str
    mode: OperatingMode
    summary: str
    requirements: list[str] = Field(default_factory=list)
    target_paths: list[Path] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None


class AgentState(BaseModel):
    task: TaskSpec
    project_root: Path
    iteration: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    findings: list[str] = Field(default_factory=list)
    changed_files: list[Path] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)

