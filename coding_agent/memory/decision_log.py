from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from coding_agent.memory.chroma_store import ChromaStore, MemoryRecord


class ArchitecturalDecision(BaseModel):
    decision: str
    rationale: str
    alternatives: list[str] = Field(default_factory=list)
    project: str = "global"
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class DecisionLog:
    def __init__(self, store: ChromaStore, project: str = "global") -> None:
        self.store = store
        self.project = project

    def record(self, decision: str, rationale: str, alternatives: list[str] | None = None) -> None:
        entry = ArchitecturalDecision(
            decision=decision,
            rationale=rationale,
            alternatives=alternatives or [],
            project=self.project,
        )
        stable_id = hashlib.sha256(decision.encode()).hexdigest()[:16]
        record = MemoryRecord(
            id=f"decision:{self.project}:{stable_id}",
            text=(
                f"Decision: {entry.decision}. "
                f"Rationale: {entry.rationale}. "
                f"Alternatives considered: {', '.join(entry.alternatives) or 'none'}."
            ),
            metadata={
                "type": "decision",
                "project": self.project,
                "recorded_at": entry.recorded_at,
            },
        )
        self.store.add([record])

    def get_decisions(self, query: str, top_k: int = 5) -> list[MemoryRecord]:
        all_records = self.store.search(query, top_k=top_k * 2)
        return [r for r in all_records if r.metadata.get("type") == "decision"][:top_k]
