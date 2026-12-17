from __future__ import annotations

import re
from typing import Any

from coding_agent.config import AppSettings
from coding_agent.tools.model_clients import (
    ChatResponse,
    ClaudeClient,
    ModelClient,
    ModelResponse,
    OllamaClient,
    generate_json,
)

# File-path tokens (e.g. MATRIMONY_AUDIT.md, src/routes/family.ts) are stripped
# before keyword matching so filenames don't accidentally trigger Claude routing.
_PATH_RE = re.compile(r"\S+\.\w{1,6}")

_COMPLEX_MARKERS = (
    "architecture",
    "security",
    "audit",
    "threat",
    "performance review",
    "security review",
)


def _call_chat(
    client: Any,
    messages: list[dict[str, Any]],
    system_prompt: str | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> ChatResponse:
    if hasattr(client, "chat"):
        return client.chat(messages, system_prompt=system_prompt, tools=tools)
    prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
    response = client.generate(prompt, system_prompt=system_prompt)
    return ChatResponse(provider=response.provider, model=response.model, content=response.content)


class ModelRouter:
    def __init__(
        self,
        config: AppSettings,
        local_client: ModelClient | None = None,
        claude_client: ModelClient | None = None,
    ) -> None:
        self.config = config
        self.local_client = local_client or OllamaClient(config.models)
        self.claude_client = claude_client or ClaudeClient(config.models)

    def route_for_prompt(self, prompt: str) -> ModelClient:
        if self.config.agent.generation_route == "ollama":
            return self.local_client
        if self.config.agent.generation_route == "claude":
            return self.claude_client
        # Strip file references so e.g. "MATRIMONY_AUDIT.md" doesn't match "audit"
        clean = _PATH_RE.sub(" ", prompt).lower()
        if any(marker in clean for marker in _COMPLEX_MARKERS):
            return self.claude_client
        return self.local_client

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        prompt_hint: str | None = None,
        provider: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        if provider is None:
            client = self.route_for_prompt(prompt if prompt_hint is None else prompt_hint)
        else:
            client = next(client for client in (self.local_client, self.claude_client) if client.provider == provider)
        return generate_json(client, prompt, system_prompt, schema) if schema is not None else client.generate(prompt, system_prompt=system_prompt)

    def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        prompt_hint: str | None = None,
    ) -> ChatResponse:
        if prompt_hint is None:
            prompt_hint = next(
                (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
        client = self.route_for_prompt(prompt_hint)
        try:
            return _call_chat(client, messages, system_prompt=system_prompt, tools=tools)
        except Exception:
            if self.config.agent.generation_route == "auto" and client is self.claude_client:
                return _call_chat(self.local_client, messages, system_prompt=system_prompt, tools=tools)
            raise

    def health_checks(self):
        return [self.local_client.health_check(), self.claude_client.health_check()]

