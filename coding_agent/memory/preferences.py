from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from coding_agent.memory.chroma_store import ChromaStore, MemoryRecord
from coding_agent.tools.model_clients import ModelClient

_log = logging.getLogger(__name__)


class Preference(BaseModel):
    key: str
    value: str
    project: str = "global"
    source: str = "extracted"


class RejectionRecord(BaseModel):
    approach: str
    reason: str
    project: str = "global"


class BugRecord(BaseModel):
    file: str
    issue: str
    fix: str
    project: str = "global"


@dataclass
class PreferenceMemory:
    store: ChromaStore
    extractor_client: ModelClient
    project: str = "global"

    def extract_and_store(self, task_summary: str, generation: str, delivery_status: str) -> list[Preference]:
        if delivery_status != "passed":
            return []
        preferences = self.extract(task_summary, generation)
        self.store_preferences(preferences)
        return preferences

    def extract(self, task_summary: str, generation: str) -> list[Preference]:
        prompt = (
            "Extract explicit coding preferences from this completed task.\n"
            "Look for: language choices, library preferences, naming conventions, "
            "code style, architecture patterns, testing frameworks.\n\n"
            f"Task: {task_summary}\n\n"
            f"Generated output (first 2000 chars):\n{generation[:2000]}\n\n"
            "Return JSON only:\n"
            '{"preferences": [{"key": "language", "value": "Python"}, ...]}\n'
            "Return an empty list if no clear preferences can be extracted."
        )
        try:
            response = self.extractor_client.generate(
                prompt,
                system_prompt="You are a preference extractor. Return strict JSON only.",
            )
            return self._parse_preferences(response.content)
        except Exception:
            _log.debug("Preference extraction failed", exc_info=True)
            return []

    def store_rejection(self, approach: str, reason: str) -> None:
        stable_id = hashlib.sha256((approach + reason).encode()).hexdigest()[:16]
        record = MemoryRecord(
            id=f"rejection:{stable_id}",
            text=f"Rejected approach: {approach}. Reason: {reason}",
            metadata={"type": "rejection", "project": self.project, "approach": approach[:200]},
        )
        self.store.add([record])

    def store_bug(self, file: str, issue: str, fix: str) -> None:
        stable_id = hashlib.sha256((file + issue).encode()).hexdigest()[:16]
        record = MemoryRecord(
            id=f"bug:{stable_id}",
            text=f"Bug in {file}: {issue}. Fix applied: {fix}",
            metadata={"type": "bug_history", "project": self.project, "file": file},
        )
        self.store.add([record])

    def get_relevant_context(self, query: str, top_k: int = 5) -> str:
        records = self.store.search(query, top_k=top_k)
        if not records:
            return ""
        lines = []
        for record in records:
            record_type = record.metadata.get("type", "memory")
            lines.append(f"[{record_type}] {record.text}")
        return "\n".join(lines)

    def store_preferences(self, preferences: list[Preference]) -> None:
        records = [
            MemoryRecord(
                id=f"pref:{self.project}:{pref.key}",
                text=f"Preference: {pref.key} = {pref.value}",
                metadata={
                    "type": "preference",
                    "project": self.project,
                    "key": pref.key,
                    "value": pref.value,
                },
            )
            for pref in preferences
        ]
        self.store.add(records)

    def _parse_preferences(self, content: str) -> list[Preference]:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            if stripped.lower().startswith("json"):
                stripped = stripped[4:].strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1:
            return []
        payload = json.loads(stripped[start : end + 1])
        return [
            Preference(
                key=item.get("key", "unknown"),
                value=item.get("value", ""),
                project=self.project,
            )
            for item in payload.get("preferences", [])
            if item.get("key") and item.get("value")
        ]
