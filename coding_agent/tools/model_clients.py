from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

import requests

from coding_agent.config import ModelConfig


_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelResponse:
    provider: str
    model: str
    content: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatResponse:
    provider: str
    model: str
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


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


def _parse_tool_call_from_text(content: str, allowed_names: set[str]) -> list[ToolCall]:
    """Recover a JSON tool call when a local model emits JSON in message text."""
    if not content or not allowed_names:
        return []
    stripped = content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    candidate = fence_match.group(1) if fence_match else stripped
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return []
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict):
        return []
    name = parsed.get("name")
    args = parsed.get("arguments", {})
    if isinstance(name, str) and name in allowed_names and isinstance(args, dict):
        return [ToolCall(id=f"call_{uuid4().hex[:8]}", name=name, arguments=args)]
    return []


class OllamaClient:
    provider = "ollama"

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.base_url = config.ollama_base_url.rstrip("/")

    def _post(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        body = {"model": self.config.local_model, "stream": False, **body}
        if self.config.ollama_keep_alive is not None:
            body["keep_alive"] = self.config.ollama_keep_alive

        url = f"{self.base_url}/api/{endpoint}"
        timeout = self.config.local_model_timeout_seconds
        response = requests.post(url, json=body, timeout=timeout)
        if response.status_code == 400 and "tools" in body:
            body.pop("tools")
            response = requests.post(url, json=body, timeout=timeout)
        response.raise_for_status()
        payload = response.json()

        cached_tokens = payload.get("prompt_eval_cached_count")
        if cached_tokens is not None:
            _log.debug(
                "Ollama prompt cache for %s: prompt_eval_cached_count=%s",
                self.config.local_model,
                cached_tokens,
            )
        elif (duration := payload.get("prompt_eval_duration")) is not None:
            _log.debug(
                "Ollama prompt evaluation for %s: prompt_eval_duration_ns=%s",
                self.config.local_model,
                duration,
            )
        return payload

    def generate(
        self, prompt: str, system_prompt: str | None = None, *, schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        full_prompt = prompt if not system_prompt else f"{system_prompt}\n\nUser request:\n{prompt}"
        body: dict[str, Any] = {"prompt": full_prompt}
        if schema is not None:
            body["format"] = schema
            body["options"] = {"temperature": 0}
        payload = self._post("generate", body)
        return ModelResponse(
            provider=self.provider,
            model=self.config.local_model,
            content=payload.get("response", "").strip(),
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        ollama_messages: list[dict[str, Any]] = []
        if system_prompt:
            ollama_messages.append({"role": "system", "content": system_prompt})
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content", "")}
                if msg.get("tool_calls"):
                    entry["tool_calls"] = [
                        {"function": {"name": tc["name"], "arguments": tc.get("arguments", {})}}
                        for tc in msg["tool_calls"]
                    ]
                ollama_messages.append(entry)
            elif role == "tool":
                ollama_messages.append({"role": "tool", "content": msg.get("content", "")})
            else:
                ollama_messages.append({"role": role, "content": msg.get("content", "")})

        body: dict[str, Any] = {"messages": ollama_messages}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for tool in tools
            ]

        payload = self._post("chat", body)
        message = payload.get("message", {})
        content = (message.get("content") or "").strip()

        parsed_calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            fn = raw_call.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name and isinstance(args, dict):
                parsed_calls.append(ToolCall(id=f"call_{uuid4().hex[:8]}", name=name, arguments=args))

        if not parsed_calls and tools:
            allowed_names = {tool["name"] for tool in tools}
            parsed_calls = _parse_tool_call_from_text(content, allowed_names)
            if parsed_calls:
                content = ""

        return ChatResponse(
            provider=self.provider,
            model=self.config.local_model,
            content=content,
            tool_calls=parsed_calls,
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


def generate_json(
    client: ModelClient, prompt: str, system_prompt: str | None, schema: dict[str, Any],
) -> ModelResponse:
    if isinstance(client, OllamaClient):
        return client.generate(prompt, system_prompt=system_prompt, schema=schema)
    return client.generate(prompt, system_prompt=system_prompt)


class ClaudeClient:
    provider = "claude"

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.api_key = os.getenv("ANTHROPIC_API_KEY")

    def _post_messages(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        cache_enabled = self.config.claude_prompt_caching
        if cache_enabled:
            body = {**body, "cache_control": {"type": "ephemeral"}}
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
        if cache_enabled:
            usage = payload.get("usage") or {}
            _log.debug(
                "Claude prompt cache for %s: cache_read_input_tokens=%s cache_creation_input_tokens=%s",
                body["model"],
                usage.get("cache_read_input_tokens", 0),
                usage.get("cache_creation_input_tokens", 0),
            )
        return payload

    def generate(
        self, prompt: str, system_prompt: str | None = None, *, max_tokens: int | None = None,
    ) -> ModelResponse:
        body: dict[str, Any] = {
            "model": self.config.claude_model,
            "max_tokens": min(self.config.claude_max_tokens, max_tokens) if max_tokens is not None else self.config.claude_max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            body["system"] = system_prompt

        payload = self._post_messages(body)
        content_blocks = payload.get("content", [])
        text = "\n".join(
            block.get("text", "") for block in content_blocks if block.get("type") == "text"
        )
        return ModelResponse(
            provider=self.provider,
            model=self.config.claude_model,
            content=text.strip(),
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        anthropic_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg.get("content", ""),
                }
                if anthropic_messages and anthropic_messages[-1]["role"] == "user" and isinstance(
                    anthropic_messages[-1]["content"], list
                ):
                    anthropic_messages[-1]["content"].append(block)
                else:
                    anthropic_messages.append({"role": "user", "content": [block]})
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc.get("arguments", {}),
                        }
                    )
                anthropic_messages.append({"role": "assistant", "content": blocks or ""})
            else:
                anthropic_messages.append({"role": "user", "content": msg.get("content", "")})

        body: dict[str, Any] = {
            "model": self.config.claude_model,
            "max_tokens": self.config.claude_max_tokens,
            "messages": anthropic_messages,
        }
        if system_prompt:
            body["system"] = system_prompt
        if tools:
            body["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {"type": "object", "properties": {}}),
                }
                for tool in tools
            ]

        payload = self._post_messages(body)
        content_blocks = payload.get("content", [])
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in content_blocks:
            block_type = block.get("type")
            if block_type == "text" and block.get("text"):
                texts.append(block["text"])
            elif block_type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id") or f"call_{uuid4().hex[:8]}",
                        name=block.get("name", ""),
                        arguments=block.get("input") or {},
                    )
                )
        return ChatResponse(
            provider=self.provider,
            model=self.config.claude_model,
            content="\n".join(texts).strip(),
            tool_calls=tool_calls,
        )

    def health_check(self) -> HealthCheck:
        if not self.api_key:
            return HealthCheck(self.provider, False, "ANTHROPIC_API_KEY is not set")
        return HealthCheck(self.provider, True, "API key is configured")

