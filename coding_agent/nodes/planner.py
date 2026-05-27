from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from coding_agent.memory.project_index import ProjectIndex
from coding_agent.orchestrator.state import OperatingMode, TaskSpec


class PlanAction(StrEnum):
    INDEX_PROJECT = "index_project"
    READ_TARGETS = "read_targets"
    GENERATE_CODE = "generate_code"
    MODIFY_CODE = "modify_code"
    REPRODUCE_BUG = "reproduce_bug"
    RUN_TESTS = "run_tests"
    RUN_STATIC_ANALYSIS = "run_static_analysis"
    DELIVER = "deliver"


class PlanStep(BaseModel):
    action: PlanAction
    description: str
    target_paths: list[Path] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    mode: OperatingMode
    summary: str
    steps: list[PlanStep]


class PlannerNode:
    def run(self, task: TaskSpec, project_index: ProjectIndex | None = None) -> ExecutionPlan:
        steps: list[PlanStep] = []

        if task.mode in {
            OperatingMode.FEATURE,
            OperatingMode.TARGETED_DEBUG,
            OperatingMode.FULL_AUDIT,
        }:
            steps.append(
                PlanStep(
                    action=PlanAction.INDEX_PROJECT,
                    description="Index the project and retrieve relevant code context.",
                )
            )

        if task.target_paths:
            steps.append(
                PlanStep(
                    action=PlanAction.READ_TARGETS,
                    description="Read user-mentioned files before planning edits.",
                    target_paths=task.target_paths,
                )
            )

        if task.mode == OperatingMode.GREENFIELD:
            steps.append(
                PlanStep(
                    action=PlanAction.GENERATE_CODE,
                    description="Generate the requested new implementation.",
                )
            )
        elif task.mode == OperatingMode.FEATURE:
            steps.append(
                PlanStep(
                    action=PlanAction.MODIFY_CODE,
                    description="Modify the existing project while preserving current behavior.",
                )
            )
        elif task.mode == OperatingMode.TARGETED_DEBUG:
            steps.extend(
                [
                    PlanStep(
                        action=PlanAction.REPRODUCE_BUG,
                        description="Reproduce or reason through the reported failure.",
                    ),
                    PlanStep(
                        action=PlanAction.MODIFY_CODE,
                        description="Apply a targeted fix and add a regression path.",
                    ),
                ]
            )
        elif task.mode == OperatingMode.FULL_AUDIT:
            steps.append(
                PlanStep(
                    action=PlanAction.MODIFY_CODE,
                    description="Audit files in dependency-aware order and fix confirmed issues.",
                )
            )

        steps.extend(
            [
                PlanStep(action=PlanAction.RUN_TESTS, description="Run the detected test suite."),
                PlanStep(
                    action=PlanAction.RUN_STATIC_ANALYSIS,
                    description="Run available static analysis and security checks.",
                ),
                PlanStep(action=PlanAction.DELIVER, description="Summarize changes and results."),
            ]
        )

        file_count = len(project_index.files) if project_index else 0
        summary = f"{task.mode.value}: {task.summary}"
        if file_count:
            summary = f"{summary} ({file_count} indexed files)"
        return ExecutionPlan(mode=task.mode, summary=summary, steps=steps)

