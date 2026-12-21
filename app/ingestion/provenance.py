"""Provenance registry validating chunk_id <-> document_id integrity."""

from __future__ import annotations

from app.models import Chunk, Document


class ProvenanceRegistry:
    """Authoritative in-memory map connecting every chunk back to its source document."""

    def __init__(self, documents: list[Document], chunks: list[Chunk]) -> None:
        self.documents: dict[str, Document] = {d.id: d for d in documents}
        self.chunks: dict[str, Chunk] = {c.id: c for c in chunks}
        self.doc_to_chunks: dict[str, list[str]] = {}
        for c in chunks:
            self.doc_to_chunks.setdefault(c.document_id, []).append(c.id)

    def resolve_chunk(self, chunk_id: str) -> tuple[Chunk | None, Document | None]:
        chunk = self.chunks.get(chunk_id)
        if not chunk:
            return None, None
        return chunk, self.documents.get(chunk.document_id)

    def verify_integrity(self) -> list[str]:
        errors: list[str] = []
        for c in self.chunks.values():
            if c.document_id not in self.documents:
                errors.append(f"Orphan chunk {c.id} references missing document {c.document_id}")
        return errors
