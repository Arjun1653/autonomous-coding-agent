from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolObservation:
    tool: str
    args_key: str
    summary: str
    excerpt: str
    provider: str = ""


@dataclass
class SessionContext:
    """Shared session context across Ollama, Claude, ChatAgent, and AgentLoop."""

    max_history_messages: int = 20
    max_observations: int = 12
    max_loop_runs: int = 5
    history: list[dict[str, Any]] = field(default_factory=list)
    observations: list[ToolObservation] = field(default_factory=list)
    loop_runs: list[str] = field(default_factory=list)

    def record_turn(self, user_input: str, assistant_text: str) -> None:
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": assistant_text})
        if len(self.history) > self.max_history_messages:
            self.history = self.history[-self.max_history_messages :]

    def record_observation(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None,
        output: str,
        provider: str = "",
        excerpt_limit: int = 800,
    ) -> None:
        args = arguments or {}
        args_key = json.dumps(args, sort_keys=True, default=str)
        args_str = ", ".join(f"{k}={v!r}" for k, v in sorted(args.items()))
        summary = f"{tool_name}({args_str})"
        cleaned = output.strip()
        if len(cleaned) > excerpt_limit:
            cleaned = cleaned[:excerpt_limit] + "\n... [excerpt truncated]"
        obs = ToolObservation(
            tool=tool_name,
            args_key=args_key,
            summary=summary,
            excerpt=cleaned,
            provider=provider,
        )
        # Replace older observation for the same tool call so context stays fresh and deduplicated.
        self.observations = [
            item for item in self.observations if not (item.tool == tool_name and item.args_key == args_key)
        ]
        self.observations.append(obs)
        if len(self.observations) > self.max_observations:
            self.observations = self.observations[-self.max_observations :]

    def record_loop_run(
        self,
        task_summary: str,
        status: str,
        iterations: int,
        changed_files: list[str] | None = None,
    ) -> None:
        files_part = ", ".join(changed_files[:10]) if changed_files else "none"
        entry = (
            f"Task: {task_summary} | status={status} | iterations={iterations} | files={files_part}"
        )
        self.loop_runs.append(entry)
        if len(self.loop_runs) > self.max_loop_runs:
            self.loop_runs = self.loop_runs[-self.max_loop_runs :]

    def format_for_chat(self, max_chars: int = 4000) -> str:
        sections: list[str] = []
        if self.observations:
            obs_lines = ["Recently inspected in this session (shared across models):"]
            for obs in self.observations:
                origin = f" via {obs.provider}" if obs.provider else ""
                obs_lines.append(f"- {obs.summary}{origin}:\n{obs.excerpt}")
            sections.append("\n".join(obs_lines))
        if self.loop_runs:
            loop_lines = ["Recent AgentLoop runs in this session:"]
            loop_lines.extend(f"- {item}" for item in self.loop_runs)
            sections.append("\n".join(loop_lines))
        combined = "\n\n".join(sections)
        if len(combined) <= max_chars:
            return combined
        return combined[-max_chars:]

    def format_for_loop(self, max_chars: int = 3000) -> str:
        sections: list[str] = []
        recent_turns = self.history[-6:]
        if recent_turns:
            turn_lines = ["### Recent Chat Context"]
            for msg in recent_turns:
                role = str(msg.get("role", "user")).capitalize()
                content = str(msg.get("content", "")).strip()
                if len(content) > 400:
                    content = content[:400] + "..."
                turn_lines.append(f"- {role}: {content}")
            sections.append("\n".join(turn_lines))
        if self.observations:
            obs_lines = ["### Recently Inspected Files & Outputs"]
            for obs in self.observations[-6:]:
                obs_lines.append(f"- {obs.summary}:\n{obs.excerpt[:500]}")
            sections.append("\n".join(obs_lines))
        combined = "\n\n".join(sections)
        if len(combined) <= max_chars:
            return combined
        return combined[:max_chars]

    def clear(self) -> None:
        self.history.clear()
        self.observations.clear()
        self.loop_runs.clear()
