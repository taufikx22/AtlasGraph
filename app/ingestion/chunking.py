"""Deterministic section-aware chunking with stable shared chunk IDs."""

from __future__ import annotations

import re

from app.ingestion.loaders import sha256_text
from app.ingestion.parsers import parse_markdown_sections
from app.models import Chunk, Document


def make_chunk_id(document_id: str, section_ordinal: int, chunk_ordinal: int) -> str:
    """Stable identifier shared across source store, Neo4j/graph provenance, pgvector, and evals."""
    return f"{document_id}_sec_{section_ordinal:02d}_chunk_{chunk_ordinal:03d}"


def estimate_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(buffer) + len(para) + 2 <= max_chars:
            buffer = f"{buffer}\n\n{para}".strip() if buffer else para
        else:
            if buffer:
                pieces.append(buffer)
            if len(para) <= max_chars:
                buffer = para
            else:
                # Sentence/window fallback for very large paragraphs
                start = 0
                step = max(1, max_chars - overlap_chars)
                while start < len(para):
                    end = min(len(para), start + max_chars)
                    pieces.append(para[start:end].strip())
                    if end >= len(para):
                        break
                    start += step
                buffer = ""

    if buffer:
        pieces.append(buffer)

    if overlap_chars > 0 and len(pieces) > 1:
        overlapped: list[str] = [pieces[0]]
        for idx in range(1, len(pieces)):
            prefix = pieces[idx - 1][-overlap_chars:].lstrip()
            combined = f"...{prefix}\n\n{pieces[idx]}" if prefix else pieces[idx]
            overlapped.append(combined)
        return overlapped
    return pieces


def chunk_document(doc: Document, max_chars: int = 900, overlap_chars: int = 120) -> list[Chunk]:
    """Convert a normalized Document into deterministic provenance-bearing Chunks."""
    sections = parse_markdown_sections(doc.body, fallback_title=doc.title)
    chunks: list[Chunk] = []

    for section in sections:
        pieces = _split_long_text(section.text, max_chars=max_chars, overlap_chars=overlap_chars)
        for idx, text in enumerate(pieces):
            cid = make_chunk_id(doc.id, section.ordinal, idx)
            chunks.append(
                Chunk(
                    id=cid,
                    document_id=doc.id,
                    ordinal=len(chunks),
                    section_ordinal=section.ordinal,
                    section_path=section.section_path,
                    text=text,
                    token_count=estimate_tokens(text),
                    content_hash=sha256_text(text),
                    metadata={
                        "title": doc.title,
                        "document_type": doc.document_type,
                        "published_at": doc.published_at,
                        "visibility": doc.visibility,
                        "tenant_id": doc.tenant_id,
                        "allowed_roles": doc.allowed_roles,
                        "source_uri": doc.source_uri,
                    },
                )
            )
    return chunks
