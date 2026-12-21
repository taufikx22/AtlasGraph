"""Hybrid retriever fusing vector and graph retrieval with shared chunk IDs and RRF."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.models import AccessContext, GraphFact, GraphPath, RetrievedChunk
from app.retrieval.graph import GraphRetriever
from app.retrieval.reranker import rerank_chunks
from app.retrieval.vector import VectorRetriever


@dataclass
class HybridResult:
    chunks: list[RetrievedChunk]
    graph_paths: list[GraphPath]
    graph_facts: list[GraphFact]
    graph_entities: list[str]
    graph_template: str | None
    vector_candidates: int
    vector_latency_ms: float
    graph_latency_ms: float
    reranker_latency_ms: float


def reciprocal_rank_fusion(
    vector_chunks: list[RetrievedChunk],
    graph_chunks: list[RetrievedChunk],
    *,
    k: int = 20,
    vector_weight: float = 1.0,
    graph_weight: float = 1.0,
    top_k: int = 8,
) -> list[RetrievedChunk]:
    """Merge ranked vector and graph chunks by shared chunk_id using weighted RRF."""
    scores: dict[str, float] = {}
    chosen: dict[str, RetrievedChunk] = {}
    sources: dict[str, set[str]] = {}

    for rank, ch in enumerate(vector_chunks, start=1):
        scores[ch.chunk_id] = scores.get(ch.chunk_id, 0.0) + vector_weight / (k + rank)
        chosen.setdefault(ch.chunk_id, ch)
        sources.setdefault(ch.chunk_id, set()).add("vector")

    for rank, ch in enumerate(graph_chunks, start=1):
        scores[ch.chunk_id] = scores.get(ch.chunk_id, 0.0) + graph_weight / (k + rank)
        chosen.setdefault(ch.chunk_id, ch)
        sources.setdefault(ch.chunk_id, set()).add("graph")

    max_sc = max(scores.values(), default=1.0)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    merged: list[RetrievedChunk] = []
    for cid, sc in ranked:
        src_set = sources[cid]
        src_label = "hybrid" if len(src_set) == 2 else next(iter(src_set))
        base = chosen[cid]
        merged.append(
            base.model_copy(
                update={
                    "score": round(sc / max(max_sc, 1e-6), 5),
                    "source": src_label,
                }
            )
        )
    return merged


class HybridRetriever:
    """Orchestrates vector-only, graph-only, and hybrid (+ optional rerank) retrieval."""

    def __init__(self, vector_retriever: VectorRetriever, graph_retriever: GraphRetriever) -> None:
        self.vector_retriever = vector_retriever
        self.graph_retriever = graph_retriever

    def retrieve(
        self,
        question: str,
        *,
        mode: str,  # vector | graph | hybrid
        access: AccessContext,
        top_k: int = 8,
        template_name: str | None = None,
        entity_ids: list[str] | None = None,
        max_hops: int = 3,
        use_reranker: bool = False,
    ) -> HybridResult:
        vec_chunks: list[RetrievedChunk] = []
        graph_chunks: list[RetrievedChunk] = []
        graph_paths: list[GraphPath] = []
        graph_facts: list[GraphFact] = []
        graph_entities: list[str] = []
        used_template: str | None = None
        vec_ms = graph_ms = rerank_ms = 0.0

        if mode in ("vector", "hybrid"):
            t0 = time.perf_counter()
            vec_chunks = self.vector_retriever.retrieve(
                question, top_k=top_k if mode == "vector" else max(top_k, 10), access=access
            )
            vec_ms = (time.perf_counter() - t0) * 1000.0

        if mode in ("graph", "hybrid"):
            t0 = time.perf_counter()
            gres = self.graph_retriever.retrieve(
                question,
                access=access,
                template_name=template_name,
                entity_ids=entity_ids,
                max_hops=max_hops,
                top_k_chunks=top_k if mode == "graph" else max(top_k, 10),
            )
            graph_ms = (time.perf_counter() - t0) * 1000.0
            graph_paths = gres.paths
            graph_facts = gres.facts
            graph_entities = gres.entities
            graph_chunks = gres.chunks
            used_template = gres.template_name

        if mode == "vector":
            merged = vec_chunks[:top_k]
        elif mode == "graph":
            merged = graph_chunks[:top_k]
        else:
            merged = reciprocal_rank_fusion(vec_chunks, graph_chunks, top_k=top_k)

        if use_reranker and merged:
            t0 = time.perf_counter()
            merged = rerank_chunks(question, merged, graph_facts, top_k=top_k)
            rerank_ms = (time.perf_counter() - t0) * 1000.0

        return HybridResult(
            chunks=merged,
            graph_paths=graph_paths,
            graph_facts=graph_facts,
            graph_entities=graph_entities,
            graph_template=used_template,
            vector_candidates=len(vec_chunks),
            vector_latency_ms=round(vec_ms, 2),
            graph_latency_ms=round(graph_ms, 2),
            reranker_latency_ms=round(rerank_ms, 2),
        )
