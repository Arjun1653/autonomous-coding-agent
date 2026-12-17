from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from coding_agent.nodes.planner import ExecutionPlan
from coding_agent.orchestrator.router import ModelRouter
from coding_agent.tools.model_clients import ModelResponse
from coding_agent.tools.structured_patch import StructuredPatchPayload

# Hard caps to keep prompts within model context windows
_MAX_CONTEXT_BYTES = 80_000
_MAX_FILE_BYTES = 12_000

_PATCH_SCHEMA = """\
Output your implementation as a single JSON object — no markdown fences, no explanation:
{
  "summary": "one-line description of changes",
  "operations": [
    {"operation": "create",  "path": "relative/path/to/new/file.ext",      "content": "complete file content"},
    {"operation": "replace", "path": "relative/path/to/existing/file.ext",  "content": "complete new file content"},
    {"operation": "append",  "path": "relative/path/to/file.ext",           "content": "content to add at end"}
  ]
}

Rules:
- "create" for new files, "replace" to overwrite, "append" to add to end.
- All paths MUST be relative to the project root (no leading slash, no drive letter).
- Write COMPLETE file content — never truncate with "..." or "# rest unchanged".
- Output ONLY the JSON. Nothing before or after it."""


@dataclass(frozen=True)
class GenerationResult:
    plan_summary: str
    response: ModelResponse


class GeneratorNode:
    def __init__(self, router: ModelRouter) -> None:
        self.router = router

    def run(
        self,
        plan: ExecutionPlan,
        user_input: str = "",
        project_root: Path | None = None,
        project_index=None,
        memory_context: str = "",
    ) -> GenerationResult:
        context = self._gather_context(user_input, project_root, project_index)
        prompt = self._build_prompt(plan, user_input, context, memory_context)
        system = (
            "You are an autonomous coding agent. "
            "Read the provided codebase context carefully, then implement the requested changes. "
            "Output ONLY a JSON patch — no prose, no markdown."
        )
        try:
            response = self.router.generate(
                prompt,
                system_prompt=system,
                prompt_hint=user_input or plan.summary,
                schema=StructuredPatchPayload.model_json_schema(),
                **({"provider": plan.generation_provider} if plan.generation_provider else {}),
            )
        except TypeError:
            response = self.router.generate(prompt, system_prompt=system)
        return GenerationResult(plan_summary=plan.summary, response=response)

    # ------------------------------------------------------------------
    # Context gathering
    # ------------------------------------------------------------------

    def _gather_context(
        self,
        user_input: str,
        project_root: Path | None,
        project_index,
    ) -> str:
        if project_root is None:
            return ""

        sections: list[str] = []
        total: int = 0
        seen: set[Path] = set()

        def add(path: Path) -> None:
            nonlocal total
            path = path.resolve()
            if path in seen or total >= _MAX_CONTEXT_BYTES or not path.is_file():
                return
            seen.add(path)
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return
            snippet = raw[:_MAX_FILE_BYTES] + ("\n... [truncated]" if len(raw) > _MAX_FILE_BYTES else "")
            try:
                rel = path.relative_to(project_root)
            except ValueError:
                rel = path.name
            sections.append(f"### {rel}\n{snippet}")
            total += len(snippet)

        # 1. Any file path tokens found in the user's message
        for token in user_input.replace("\\", "/").split():
            token = token.strip("\"'(),")
            candidate = (project_root / token).resolve()
            if candidate.is_file():
                add(candidate)

        # 2. Spec / audit .md files in the project root
        for md in sorted(project_root.glob("*.md")):
            add(md)

        # 3. Code files from the project index, models/routes first
        if project_index is not None:
            priority = ("model", "schema", "service", "route", "controller", "view", "url", "api")
            indexed = sorted(
                project_index.files,
                key=lambda f: (0 if any(p in str(f.relative_path).lower() for p in priority) else 1),
            )
            for f in indexed[:25]:
                add(project_root / f.relative_path)

        if not sections:
            return ""

        # Prepend a compact file tree
        if project_index is not None:
            tree = "\n".join(str(f.relative_path) for f in project_index.files[:60])
            return f"### Project file tree\n{tree}\n\n" + "\n\n".join(sections)

        return "\n\n".join(sections)

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        plan: ExecutionPlan,
        user_input: str,
        context: str,
        memory_context: str,
    ) -> str:
        parts: list[str] = []
        if memory_context:
            parts.append(memory_context)
        parts.append(f"## Task\n{user_input or plan.summary}")
        parts.append("## Execution plan\n" + "\n".join(f"- {step.description}" for step in plan.steps))
        if plan.design:
            parts.append(f"## Design\n{plan.design}")
        if plan.requirements:
            parts.append("## Requirements\n" + "\n".join(f"- {item}" for item in plan.requirements))
        if plan.constraints:
            parts.append("## Constraints\n" + "\n".join(f"- {item}" for item in plan.constraints))
        parts.append(
            "Include unit, edge-case and malformed-input tests, integration tests when components interact, "
            "and a permanent regression test for each fix. Include docstrings and create or update the README "
            "with setup, usage, and test commands where the changes affect them. For a new Python project, put "
            "pytest tests under tests/. For JavaScript or TypeScript, provide an npm test script and ESLint configuration."
        )
        if context:
            parts.append(f"## Codebase context\n{context}")
        parts.append(f"## Output format\n{_PATCH_SCHEMA}")
        return "\n\n".join(parts)
