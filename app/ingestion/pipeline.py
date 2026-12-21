"""End-to-end deterministic document ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from app.ingestion.chunking import chunk_document
from app.ingestion.loaders import load_raw_documents
from app.ingestion.provenance import ProvenanceRegistry
from app.models import Chunk, Document


def run_ingestion(
    raw_dir: Path,
    normalized_dir: Path | None = None,
    chunks_dir: Path | None = None,
    *,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> tuple[list[Document], list[Chunk], ProvenanceRegistry]:
    """Load, normalize, chunk, and optionally persist documents and chunks as JSONL."""
    raw_records = load_raw_documents(raw_dir)
    documents: list[Document] = []
    chunks: list[Chunk] = []

    for rec in raw_records:
        doc = Document(
            id=rec["doc_id"],
            source_uri=rec["source_uri"],
            title=rec["title"],
            document_type=rec["document_type"],
            published_at=rec["published_at"],
            content_hash=rec["content_hash"],
            version=rec["version"],
            visibility=rec["visibility"],
            tenant_id=rec["tenant_id"],
            allowed_roles=rec["allowed_roles"],
            body=rec["body"],
        )
        documents.append(doc)
        chunks.extend(chunk_document(doc, max_chars=max_chars, overlap_chars=overlap_chars))

    registry = ProvenanceRegistry(documents, chunks)
    errors = registry.verify_integrity()
    if errors:
        raise ValueError(f"Provenance integrity check failed: {errors}")

    if normalized_dir is not None:
        normalized_dir.mkdir(parents=True, exist_ok=True)
        with (normalized_dir / "documents.jsonl").open("w", encoding="utf-8") as f:
            for d in documents:
                f.write(d.model_dump_json() + "\n")

    if chunks_dir is not None:
        chunks_dir.mkdir(parents=True, exist_ok=True)
        with (chunks_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(c.model_dump_json() + "\n")

    return documents, chunks, registry


def load_ingested_artifacts(
    normalized_dir: Path, chunks_dir: Path
) -> tuple[list[Document], list[Chunk]]:
    docs: list[Document] = []
    chunks: list[Chunk] = []
    docs_path = normalized_dir / "documents.jsonl"
    chunks_path = chunks_dir / "chunks.jsonl"
    if docs_path.exists():
        for line in docs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                docs.append(Document.model_validate(json.loads(line)))
    if chunks_path.exists():
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunks.append(Chunk.model_validate(json.loads(line)))
    return docs, chunks
