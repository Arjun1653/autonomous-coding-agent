from __future__ import annotations

from collections.abc import Callable
from threading import Event, Lock


class TaskInterrupted(Exception):
    pass


class TaskControl:
    def __init__(self, on_progress: Callable[[str, dict], None] | None = None) -> None:
        self._stop = Event()
        self._lock = Lock()
        self._stage = "Starting"
        self._detail = ""
        self._on_progress = on_progress

    def request_stop(self) -> None:
        self._stop.set()

    def checkpoint(self) -> None:
        if self._stop.is_set():
            raise TaskInterrupted(self.status())

    def record(self, event: str, payload: dict) -> None:
        if event not in {"memory_context_injected", "preferences_extracted", "delivery_created"}:
            detail = payload.get("summary") or payload.get("reason") or ""
            if event == "audit_scanned":
                detail = f"{payload['issues_remaining']} open findings after scan {payload['iteration']}"
            if event == "verification_completed":
                detail = f"Tests and analysis passed: {payload['checks_passed']}. Review passed: {payload['review_passed']}."
            with self._lock:
                self._stage = event.replace("_", " ").capitalize()
                self._detail = str(detail)
        if self._on_progress:
            self._on_progress(event, payload)

    def status(self) -> str:
        with self._lock:
            stage, detail = self._stage, self._detail
        return f"{stage}. {detail}".rstrip()


def task_instruction(text: str) -> tuple[str, str]:
    clean = text.strip()
    lower = clean.lower().rstrip("?.!")
    if clean.lower().rstrip(".!") in {"approve", "approve plan", "approve the plan", "approved", "go ahead"}:
        return "approve", ""
    if lower in {"status", "progress", "how's it going", "how is it going", "what are you doing", "what did you change"}:
        return "status", ""
    if lower == "stop" or lower.startswith(("stop and ", "pause and ")) or lower in {"pause", "cancel"}:
        return "stop", ""
    for prefix in ("instead ", "instead,", "change direction to "):
        if lower.startswith(prefix):
            return "redirect", clean[len(prefix):].strip()
    if lower in {"skip the performance pass", "skip the performance pass this time"}:
        return "skip_performance", ""
    return "question", clean
