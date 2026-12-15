from __future__ import annotations

import re

from coding_agent.config import AppSettings
from coding_agent.tools.model_clients import ClaudeClient, ModelClient, ModelResponse, OllamaClient

# File-path tokens (e.g. MATRIMONY_AUDIT.md, src/routes/family.ts) are stripped
# before keyword matching so filenames don't accidentally trigger Claude routing.
_PATH_RE = re.compile(r'\S+\.\w{1,6}')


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
        complex_markers = (
            "architecture",
            "security",
            "audit",
            "threat",
            "performance review",
            "security review",
        )
        if any(marker in clean for marker in complex_markers):
            return self.claude_client
        return self.local_client

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        client = self.route_for_prompt(prompt)
        return client.generate(prompt, system_prompt=system_prompt)

    def health_checks(self):
        return [self.local_client.health_check(), self.claude_client.health_check()]

