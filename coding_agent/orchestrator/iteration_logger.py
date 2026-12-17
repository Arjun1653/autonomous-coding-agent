from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable


class IterationLogger:
    def __init__(self, logs_dir: str | Path) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.observer: Callable[[str, dict], None] | None = None

    def write_event(self, session_id: str, event: str, payload: dict[str, Any]) -> Path:
        path = self.logs_dir / f"session-{session_id}.jsonl"
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event,
            "payload": payload,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        if self.observer:
            self.observer(event, payload)
        return path

