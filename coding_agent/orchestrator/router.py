from __future__ import annotations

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
        return self.local_client

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        prompt_hint: str | None = None,
        provider: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        if schema is not None:
            return generate_json(self.local_client, prompt, system_prompt, schema)
        return self.local_client.generate(prompt, system_prompt=system_prompt)

    def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        prompt_hint: str | None = None,
    ) -> ChatResponse:
        return _call_chat(self.local_client, messages, system_prompt=system_prompt, tools=tools)

    def health_checks(self):
        return [self.local_client.health_check(), self.claude_client.health_check()]

