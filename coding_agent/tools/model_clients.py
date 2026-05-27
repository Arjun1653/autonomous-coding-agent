from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import requests

from coding_agent.config import ModelConfig


@dataclass(frozen=True)
class ModelResponse:
    provider: str
    model: str
    content: str


@dataclass(frozen=True)
class HealthCheck:
    provider: str
    available: bool
    detail: str


class ModelClient(Protocol):
    provider: str

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        raise NotImplementedError

    def health_check(self) -> HealthCheck:
        raise NotImplementedError


class OllamaClient:
    provider = "ollama"

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.base_url = config.ollama_base_url.rstrip("/")

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        full_prompt = prompt if not system_prompt else f"{system_prompt}\n\nUser request:\n{prompt}"
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.config.local_model,
                "prompt": full_prompt,
                "stream": False,
            },
            timeout=self.config.local_model_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        return ModelResponse(
            provider=self.provider,
            model=self.config.local_model,
            content=payload.get("response", "").strip(),
        )

    def health_check(self) -> HealthCheck:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models = response.json().get("models", [])
            names = {model.get("name") for model in models}
            if self.config.local_model in names:
                return HealthCheck(self.provider, True, f"{self.config.local_model} is available")
            return HealthCheck(
                self.provider,
                False,
                f"Ollama is reachable, but {self.config.local_model} is not installed",
            )
        except requests.RequestException as exc:
            return HealthCheck(self.provider, False, f"Ollama unavailable: {exc}")


class ClaudeClient:
    provider = "claude"

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.api_key = os.getenv("ANTHROPIC_API_KEY")

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

        body: dict[str, object] = {
            "model": self.config.claude_model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            body["system"] = system_prompt

        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=body,
            timeout=self.config.claude_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        content_blocks = payload.get("content", [])
        text = "\n".join(
            block.get("text", "") for block in content_blocks if block.get("type") == "text"
        )
        return ModelResponse(
            provider=self.provider,
            model=self.config.claude_model,
            content=text.strip(),
        )

    def health_check(self) -> HealthCheck:
        if not self.api_key:
            return HealthCheck(self.provider, False, "ANTHROPIC_API_KEY is not set")
        return HealthCheck(self.provider, True, "API key is configured")

