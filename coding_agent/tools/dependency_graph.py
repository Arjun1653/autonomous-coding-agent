from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from coding_agent.memory.project_index import ProjectIndex


@dataclass(frozen=True)
class DependencyGraph:
    edges: dict[Path, list[str]]

    def leaves_first(self) -> list[Path]:
        return sorted(self.edges, key=lambda path: len(self.edges[path]))


class DependencyGraphBuilder:
    def build(self, index: ProjectIndex) -> DependencyGraph:
        return DependencyGraph(
            edges={indexed_file.relative_path: indexed_file.imports for indexed_file in index.files}
        )

