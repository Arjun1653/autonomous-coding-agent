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

_EDIT_REQUEST = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)*(?:"
    r"build|create|write|generate|make|scaffold|add|implement|extend|support|include|integrate|change|update|"
    r"remove|refactor|fix|debug|audit|repair|patch|migrate|replace|find all bugs|check everything)\b",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(?:without|only|must not|do not|don't|keep|preserve|at most|at least|no more than)\b[^.;\n]+",
    re.IGNORECASE,
)
_READ_REQUEST = re.compile(r"^(?:(?:can you|could you|would you|please)\s+)*(?:why|how|what|where|explain|show|describe)\b", re.IGNORECASE)
_BUG_REPORT = re.compile(r"\b(?:crashes|throws|is failing|is broken|returns [45]\d\d)\b|\btraceback \(most recent call last\)", re.IGNORECASE)


def is_task_request(user_input: str) -> bool:
    text = user_input.strip()
    return bool(_EDIT_REQUEST.match(text) or (not _READ_REQUEST.match(text) and _BUG_REPORT.search(text)))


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
            constraints=[match.group().strip() for match in _CONSTRAINT.finditer(user_input)],
            needs_clarification=not normalized,
            clarification_question=None if normalized else "What would you like the agent to do?",
        )

    def _detect_mode(self, lower_input: str) -> OperatingMode:
        if any(pattern in lower_input for pattern in FULL_AUDIT_PATTERNS):
            return OperatingMode.FULL_AUDIT
        if any(pattern in lower_input for pattern in TARGETED_DEBUG_PATTERNS) or re.match(r"^(fix|debug|repair)\b", lower_input):
            return OperatingMode.TARGETED_DEBUG
        if any(pattern in lower_input for pattern in FEATURE_PATTERNS):
            return OperatingMode.FEATURE
        if any(pattern in lower_input for pattern in GREENFIELD_PATTERNS):
            return OperatingMode.GREENFIELD
        return OperatingMode.FEATURE

    def _extract_requirements(self, normalized: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", normalized)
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

