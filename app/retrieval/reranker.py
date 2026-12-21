"""Cross-signal reranker combining retrieval score, lexical overlap, and graph provenance support."""

from __future__ import annotations

import re

from app.models import GraphFact, RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "and", "or", "by", "what", "which", "how", "does", "do", "all", "with", "from"}


def _keywords(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 1}


def rerank_chunks(
    question: str,
    chunks: list[RetrievedChunk],
    graph_facts: list[GraphFact],
    top_k: int,
) -> list[RetrievedChunk]:
    """Deterministic multi-signal reranker (can be swapped for cross-encoder in prod)."""
    q_kw = _keywords(question)
    fact_chunks = {f.source_chunk_id for f in graph_facts}

    rescored: list[RetrievedChunk] = []
    for ch in chunks:
        c_kw = _keywords(ch.text + " " + ch.section_path)
        overlap = len(q_kw & c_kw) / max(1, len(q_kw))
        graph_bonus = 0.12 if ch.chunk_id in fact_chunks else 0.0
        hybrid_bonus = 0.10 if ch.source == "hybrid" else 0.0
        new_score = 0.55 * ch.score + 0.30 * overlap + graph_bonus + hybrid_bonus
        rescored.append(ch.model_copy(update={"score": round(min(1.0, new_score), 5)}))

    rescored.sort(key=lambda c: c.score, reverse=True)
    return rescored[:top_k]
