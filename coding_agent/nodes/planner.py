from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from coding_agent.memory.project_index import ProjectIndex
from coding_agent.orchestrator.state import OperatingMode, TaskSpec
from coding_agent.tools.model_clients import ModelClient
from coding_agent.orchestrator.router import ModelRouter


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
    requirements: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    design: str = ""
    generation_provider: str | None = None


def describe_proposal(task: TaskSpec, plan: ExecutionPlan) -> str:
    lines = ["Proposed scope", task.summary]
    lines.extend(f"- {item}" for item in plan.requirements)
    if plan.constraints:
        lines.extend(["", "Constraints", *(f"- {item}" for item in plan.constraints)])
    if task.target_paths:
        lines.extend(["", "Named paths", *(f"- {path.as_posix()}" for path in task.target_paths)])
    lines.extend(["", "Proposed plan"])
    lines.extend(f"{index}. {step.description}" for index, step in enumerate(plan.steps, 1))
    if plan.design:
        lines.extend(["", plan.design])
    lines.extend(["", "Reply approve to start, or describe any changes to the scope or plan."])
    return "\n".join(lines)


def revise_proposal(task: TaskSpec, plan: ExecutionPlan, revision: str) -> str:
    previous_plan = "\n".join(f"{index}. {step.description}" for index, step in enumerate(plan.steps, 1))
    return (
        f"Original task:\n{task.raw_input}\n\nPreviously proposed plan:\n{previous_plan}\n{plan.design}\n\n"
        f"User revision (takes precedence over the previous proposal):\n{revision}"
    )


class PlannerNode:
    def __init__(self, design_client: ModelClient | None = None, router: ModelRouter | None = None) -> None:
        self.design_client = design_client
        self.router = router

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
                    description="Run local verification and reviews. Fix failures with Ollama and repeat within the iteration limit.",
                ),
                PlanStep(action=PlanAction.DELIVER, description="After two consecutive clean local rounds, request one final Claude review and package accepted work."),
            ]
        )

        file_count = len(project_index.files) if project_index else 0
        summary = f"{task.mode.value}: {task.summary}"
        if file_count:
            summary = f"{summary} ({file_count} indexed files)"
        design = ""
        if self.design_client is not None and not task.needs_clarification and task.mode != OperatingMode.FULL_AUDIT:
            try:
                design = self.design_client.generate(
                    task.model_dump_json(),
                    system_prompt=(
                        "Design a concise implementation plan for the structured coding task. "
                        "Identify important interfaces, constraints, and tests. Provide a plan only."
                    ),
                ).content.strip()[:6000]
            except (OSError, ValueError, RuntimeError):
                pass
        return ExecutionPlan(
            mode=task.mode, summary=summary, steps=steps, requirements=task.requirements,
            constraints=task.constraints, design=design,
            generation_provider=self.router.route_for_prompt(task.raw_input).provider if self.router else None,
        )

