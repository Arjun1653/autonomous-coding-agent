from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from coding_agent.config import MemoryConfig
from coding_agent.memory.project_index import ProjectIndex


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    text: str
    metadata: dict[str, str]


class InMemoryStore:
    def __init__(self) -> None:
        self._by_id: dict[str, MemoryRecord] = {}

    def add(self, records: list[MemoryRecord]) -> None:
        for record in records:
            self._by_id[record.id] = record

    def search(self, query: str, top_k: int = 5) -> list[MemoryRecord]:
        query_terms = {term.lower() for term in query.split()}
        all_records = list(self._by_id.values())

        def score(record: MemoryRecord) -> int:
            haystack = f"{record.text} {' '.join(record.metadata.values())}".lower()
            return sum(1 for term in query_terms if term in haystack)

        ranked = sorted(all_records, key=score, reverse=True)
        return [record for record in ranked if score(record) > 0][:top_k]


class ChromaStore:
    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self.persist_dir = Path(config.persist_dir)
        self.fallback = InMemoryStore()
        self._collection = None
        self._load_chroma_if_available()

    @property
    def using_chroma(self) -> bool:
        return self._collection is not None

    def add_project_index(self, index: ProjectIndex) -> None:
        records = [
            MemoryRecord(
                id=indexed_file.relative_path.as_posix(),
                text=(
                    f"{indexed_file.relative_path.as_posix()} "
                    f"{indexed_file.language} imports {' '.join(indexed_file.imports)} "
                    f"symbols {' '.join(indexed_file.symbols)}"
                ),
                metadata={
                    "path": indexed_file.relative_path.as_posix(),
                    "language": indexed_file.language,
                },
            )
            for indexed_file in index.files
        ]
        self.add(records)

    def add(self, records: list[MemoryRecord]) -> None:
        if not records:
            return
        if self._collection is None:
            self.fallback.add(records)
            return

        self._collection.upsert(
            ids=[record.id for record in records],
            documents=[record.text for record in records],
            metadatas=[record.metadata for record in records],
        )

    def search(self, query: str, top_k: int | None = None) -> list[MemoryRecord]:
        limit = top_k or self.config.top_k
        if self._collection is None:
            return self.fallback.search(query, limit)

        count = self._collection.count()
        if count == 0:
            return []
        n = min(limit, count)
        result = self._collection.query(query_texts=[query], n_results=n)
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        return [
            MemoryRecord(id=record_id, text=document, metadata=metadata or {})
            for record_id, document, metadata in zip(ids, documents, metadatas, strict=False)
        ]

    def delete(self, record_id: str) -> None:
        """Remove a record by ID (no-op when not found)."""
        if self._collection is None:
            self.fallback._by_id.pop(record_id, None)
            return
        try:
            self._collection.delete(ids=[record_id])
        except Exception:
            pass

    def _load_chroma_if_available(self) -> None:
        try:
            import chromadb
        except ImportError:
            return

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = client.get_or_create_collection("project_memory")

