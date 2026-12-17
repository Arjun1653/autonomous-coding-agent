from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    name: str = "Autonomous Coding Agent"
    interface: Literal["terminal", "web"] = "terminal"
    log_level: str = "INFO"
    logs_dir: Path = Path("coding_agent/logs")
    output_dir: Path = Path("coding_agent/output")


class ModelConfig(BaseModel):
    local_model: str = "qwen2.5-coder:7b"
    local_model_timeout_seconds: int = 120
    ollama_base_url: str = "http://localhost:11434"
    ollama_keep_alive: str | int | None = None
    claude_model: str = "claude-sonnet-4-6"
    claude_timeout_seconds: int = 120
    claude_max_tokens: int = 4096
    claude_prompt_caching: bool = True


GenerationRoute = Literal["auto", "ollama", "claude"]


class AgentConfig(BaseModel):
    max_iterations: int = Field(default=10, ge=1)
    # Retained for existing config files and API clients. Workflow routing is fixed.
    generation_route: GenerationRoute = "ollama"
    repeated_fix_escalation_count: int = 3
    audit_clean_passes_required: int = Field(default=2, ge=1)
    skip_performance_review: bool = False


class MemoryConfig(BaseModel):
    enabled: bool = True
    top_k: int = 5
    persist_dir: Path = Path("coding_agent/.chroma")


class ProjectIndexConfig(BaseModel):
    max_file_bytes: int = 200_000
    include_extensions: list[str] = Field(default_factory=list)
    ignore_dirs: list[str] = Field(default_factory=list)


class ToolsConfig(BaseModel):
    use_docker_sandbox: bool = True
    git_auto_commit: bool = True
    mutation_testing: bool = True


class AppSettings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    project_index: ProjectIndexConfig = Field(default_factory=ProjectIndexConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)


def load_config(path: str | Path = "config.yaml") -> AppSettings:
    config_path = Path(path)
    if not config_path.exists():
        return AppSettings()

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AppSettings.model_validate(raw)

