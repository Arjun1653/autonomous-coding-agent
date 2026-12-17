from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field

from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.orchestrator.state import AgentState, OperatingMode
from coding_agent.tools.model_clients import ModelClient, generate_json


class ParsedIntent(BaseModel):
    mode: OperatingMode
    summary: str = Field(min_length=1)
    requirements: list[str]
    constraints: list[str]
    clarification_question: str | None = None


class ParserNode:
    def __init__(self, project_root: Path, client: ModelClient | None = None) -> None:
        self.project_root = project_root
        self.intent_parser = IntentParser()
        self.client = client

    def run(self, user_input: str) -> AgentState:
        task = self.intent_parser.parse(user_input)
        if self.client is not None and not task.needs_clarification:
            try:
                response = generate_json(
                    self.client,
                    user_input,
                    system_prompt=(
                        "Extract the coding task as a JSON object with mode (greenfield, feature, "
                        "targeted_debug, or full_audit), summary, requirements (list), constraints (list), "
                        "and clarification_question (null unless meaningful work requires one answer). "
                        "Preserve explicit constraints. Return only JSON."
                    ),
                    schema=ParsedIntent.model_json_schema(),
                )
                content = response.content.strip().removeprefix("```json").removesuffix("```").strip()
                intent = ParsedIntent.model_validate_json(content)
                task = task.model_copy(update={
                    **intent.model_dump(),
                    "constraints": list(dict.fromkeys([*task.constraints, *intent.constraints])),
                    "needs_clarification": bool(intent.clarification_question),
                })
            except (OSError, ValueError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("Using local intent rules: %s", type(exc).__name__)
        return AgentState(task=task, project_root=self.project_root)

