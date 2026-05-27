from __future__ import annotations

from coding_agent.memory.chroma_store import ChromaStore
from coding_agent.orchestrator.state import TaskSpec


class ContextInjector:
    """Retrieves relevant memory entries and formats them as context for prompts."""

    def __init__(self, store: ChromaStore, top_k: int = 5) -> None:
        self.store = store
        self.top_k = top_k

    def build_context(self, task: TaskSpec) -> str:
        query = f"{task.raw_input} {task.mode.value} {' '.join(task.requirements)}"
        records = self.store.search(query, top_k=self.top_k)
        if not records:
            return ""

        sections: dict[str, list[str]] = {}
        for record in records:
            record_type = record.metadata.get("type", "memory")
            sections.setdefault(record_type, []).append(record.text)

        lines = ["## Relevant Memory Context"]
        type_labels = {
            "preference": "User Preferences",
            "decision": "Past Decisions",
            "rejection": "Previously Rejected Approaches",
            "bug_history": "Known Bug Fixes",
            "project_file": "Project Files",
        }
        for record_type, entries in sections.items():
            label = type_labels.get(record_type, record_type.replace("_", " ").title())
            lines.append(f"\n### {label}")
            for entry in entries:
                lines.append(f"- {entry}")

        return "\n".join(lines)

    def inject_into_prompt(self, base_prompt: str, task: TaskSpec) -> str:
        context = self.build_context(task)
        if not context:
            return base_prompt
        return f"{context}\n\n{base_prompt}"
