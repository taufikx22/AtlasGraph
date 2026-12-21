"""Retrieval evaluation metrics: Recall@k, MRR, nDCG@k, evidence coverage, graph accuracy."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _dedupe_preserve_order(doc_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def doc_recall_at_k(retrieved_doc_ids: Sequence[str], expected_doc_ids: Sequence[str], k: int = 8) -> float:
    if not expected_doc_ids:
        return 1.0
    top_docs = set(_dedupe_preserve_order(retrieved_doc_ids)[:k])
    expected = set(expected_doc_ids)
    return len(top_docs & expected) / len(expected)


def mean_reciprocal_rank(retrieved_doc_ids: Sequence[str], expected_doc_ids: Sequence[str]) -> float:
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    for rank, doc_id in enumerate(_dedupe_preserve_order(retrieved_doc_ids), start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: Sequence[str], expected_doc_ids: Sequence[str], k: int = 8) -> float:
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    unique_docs = _dedupe_preserve_order(retrieved_doc_ids)[:k]
    dcg = sum(1.0 / math.log2(rank + 1) for rank, d in enumerate(unique_docs, start=1) if d in expected)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evidence_term_coverage(texts: Sequence[str], expected_terms: Sequence[str]) -> float:
    if not expected_terms:
        return 1.0
    blob = "\n".join(texts).lower()
    hits = sum(1 for t in expected_terms if t.lower() in blob)
    return hits / len(expected_terms)


def graph_entity_recall(discovered_entity_ids: Sequence[str], expected_entity_ids: Sequence[str]) -> float:
    if not expected_entity_ids:
        return 1.0
    disc = set(discovered_entity_ids)
    exp = set(expected_entity_ids)
    return len(disc & exp) / len(exp)
