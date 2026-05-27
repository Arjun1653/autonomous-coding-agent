from __future__ import annotations

from pathlib import Path

from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.orchestrator.state import AgentState


class ParserNode:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.intent_parser = IntentParser()

    def run(self, user_input: str) -> AgentState:
        task = self.intent_parser.parse(user_input)
        return AgentState(task=task, project_root=self.project_root)

