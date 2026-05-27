from __future__ import annotations

import re
from pathlib import Path

from coding_agent.orchestrator.state import OperatingMode, TaskSpec


FULL_AUDIT_PATTERNS = (
    "debug this",
    "find all bugs",
    "audit this",
    "audit this codebase",
    "check everything",
)

TARGETED_DEBUG_PATTERNS = (
    "crash",
    "crashes",
    "traceback",
    "exception",
    "error",
    "bug",
    "fails",
    "failing",
    "500",
    "keyerror",
    "typeerror",
    "indexerror",
)

FEATURE_PATTERNS = (
    "add ",
    "implement ",
    "extend ",
    "support ",
    "include ",
    "integrate ",
    "change ",
    "update ",
)

GREENFIELD_PATTERNS = (
    "build ",
    "create ",
    "write ",
    "generate ",
    "make ",
    "scaffold ",
)


class IntentParser:
    def parse(self, user_input: str) -> TaskSpec:
        normalized = " ".join(user_input.strip().split())
        lower_input = normalized.lower()
        mode = self._detect_mode(lower_input)

        requirements = self._extract_requirements(normalized)
        target_paths = self._extract_paths(normalized)

        return TaskSpec(
            raw_input=user_input,
            mode=mode,
            summary=self._summarize(normalized, mode),
            requirements=requirements,
            target_paths=target_paths,
            constraints=[],
        )

    def _detect_mode(self, lower_input: str) -> OperatingMode:
        if any(pattern in lower_input for pattern in FULL_AUDIT_PATTERNS):
            return OperatingMode.FULL_AUDIT
        if any(pattern in lower_input for pattern in TARGETED_DEBUG_PATTERNS):
            return OperatingMode.TARGETED_DEBUG
        if any(pattern in lower_input for pattern in FEATURE_PATTERNS):
            return OperatingMode.FEATURE
        if any(pattern in lower_input for pattern in GREENFIELD_PATTERNS):
            return OperatingMode.GREENFIELD
        return OperatingMode.FEATURE

    def _extract_requirements(self, normalized: str) -> list[str]:
        parts = re.split(r"\b(?:and|with|plus|also)\b|[,;]", normalized, flags=re.IGNORECASE)
        requirements = [part.strip(" .") for part in parts if part.strip(" .")]
        return requirements or [normalized]

    def _extract_paths(self, normalized: str) -> list[Path]:
        candidates = re.findall(
            r"(?:(?:[A-Za-z]:)?[\\/]?[\w.-]+(?:[\\/][\w.-]+)+|\b[\w.-]+\.[A-Za-z0-9]{1,8}\b)",
            normalized,
        )
        return [Path(candidate) for candidate in candidates]

    def _summarize(self, normalized: str, mode: OperatingMode) -> str:
        if len(normalized) <= 120:
            return normalized
        return f"{normalized[:117]}..."

