"""Strict citation validation preventing fabricated or unresolvable source references."""

from __future__ import annotations

import re

from app.ingestion.provenance import ProvenanceRegistry
from app.models import Citation, CitationValidationResult, RetrievedChunk

# Matches [doc_001:doc_001_sec_02_chunk_000]
CITATION_TOKEN_RE = re.compile(r"\[([A-Za-z0-9_-]+):([A-Za-z0-9_-]+)\]")


def validate_citations(
    answer_text: str,
    retrieved_chunks: list[RetrievedChunk],
    provenance: ProvenanceRegistry,
    *,
    extra_valid_chunk_ids: set[str] | None = None,
    strip_invalid: bool = True,
) -> tuple[str, list[Citation], CitationValidationResult]:
    """Validate every [document_id:chunk_id] claim citation against retrieved evidence.

    Checks:
      1. chunk_id exists in the retrieved evidence set (or valid graph provenance set)
      2. chunk_id resolves to a real Chunk in ProvenanceRegistry
      3. document_id matches the chunk's authoritative Document
    """
    allowed_cids = {c.chunk_id for c in retrieved_chunks}
    if extra_valid_chunk_ids:
        allowed_cids |= extra_valid_chunk_ids

    matches = list(CITATION_TOKEN_RE.finditer(answer_text))
    valid_citations: list[Citation] = []
    seen_cids: set[str] = set()
    invalid_tokens: list[str] = []

    for m in matches:
        doc_id, chunk_id = m.group(1), m.group(2)
        raw_token = m.group(0)
        ch, doc = provenance.resolve_chunk(chunk_id)
        if chunk_id not in allowed_cids or ch is None or doc is None or doc.id != doc_id:
            invalid_tokens.append(raw_token)
            continue
        if chunk_id not in seen_cids:
            seen_cids.add(chunk_id)
            valid_citations.append(
                Citation(
                    chunk_id=ch.id,
                    document_id=doc.id,
                    section_path=ch.section_path,
                    excerpt=ch.text[:220].replace("\n", " ").strip(),
                )
            )

    cleaned_answer = answer_text
    action = "accepted"
    if invalid_tokens:
        if strip_invalid:
            for tok in set(invalid_tokens):
                cleaned_answer = cleaned_answer.replace(tok, "[citation removed: unverified]")
            action = "stripped_invalid"
        else:
            cleaned_answer = (
                "Response blocked by citation validator: answer contained unverified citations."
            )
            valid_citations = []
            action = "refused"

    # Count non-header bullet claims without any citation marker
    bullet_lines = [ln.strip() for ln in cleaned_answer.splitlines() if ln.strip().startswith("- ")]
    uncited = sum(1 for ln in bullet_lines if not CITATION_TOKEN_RE.search(ln))

    validation = CitationValidationResult(
        valid=len(invalid_tokens) == 0,
        checked_count=len(matches),
        valid_count=len(matches) - len(invalid_tokens),
        invalid_citations=sorted(set(invalid_tokens)),
        uncited_claims=uncited,
        action_taken=action,
    )
    return cleaned_answer, valid_citations, validation
