"""Core AtlasGraphService orchestrating ingestion, retrieval, routing, generation, and tracing."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from app.config.settings import Settings, get_settings
from app.generation.answer import generate_answer
from app.generation.citations import validate_citations
from app.generation.context import build_grounded_context
from app.graph.extraction import run_graph_extraction
from app.graph.repository import GraphRepository, LocalGraphRepository, Neo4jGraphRepository
from app.graph.resolution import EntityResolver
from app.graph.schema import load_ontology
from app.ingestion.pipeline import load_ingested_artifacts, run_ingestion
from app.ingestion.provenance import ProvenanceRegistry
from app.llm.providers import (
    LLMProvider,
    get_optional_llm_provider,
    list_available_providers,
    resolve_llm_provider,
)
from app.models import (
    AccessContext,
    Citation,
    GraphPath,
    QueryTrace,
    RetrievedChunk,
    RouteType,
)
from app.observability.events import emit_query_audit
from app.observability.metrics import MetricsRegistry
from app.observability.tracing import TraceCollector, new_trace_id
from app.retrieval.embeddings import Embedder, TfidfEmbedder, build_embedder
from app.retrieval.graph import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.router import QueryRouter
from app.retrieval.vector import (
    LocalVectorStore,
    PgVectorStore,
    VectorRetriever,
    VectorStore,
    build_vector_records,
)


@dataclass
class QueryResponseBundle:
    answer: str
    route: str
    confidence: float
    citations: list[Citation]
    evidence: list[RetrievedChunk]
    graph_paths: list[GraphPath]
    trace_id: str
    trace: QueryTrace
    refused: bool = False


class AtlasGraphService:
    """Unified application service usable from FastAPI, CLI scripts, eval harness, and tests."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        llm: LLMProvider | None = None,
        disable_entity_resolution: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.ontology = load_ontology(self.settings.ontology_path)
        self.metrics = MetricsRegistry()
        self.router = QueryRouter(hybrid_threshold=self.settings.router_hybrid_threshold)
        fixed_dim = (
            self.settings.embedding_dim
            if (self.settings.backend == "prod" or self.settings.embedding_provider == "tfidf")
            else None
        )
        self.embedder = embedder or build_embedder(
            self.settings.embedding_provider,
            self.settings.embedding_model,
            fixed_dim=fixed_dim,
            nvidia_embed_model=self.settings.nvidia_embed_model,
            nvidia_base_url=self.settings.nvidia_base_url,
        )
        self.llm = llm if llm is not None else get_optional_llm_provider(self.settings)
        self.disable_entity_resolution = disable_entity_resolution

        if self.settings.backend == "prod":
            self.graph_repo: GraphRepository = Neo4jGraphRepository(
                uri=self.settings.neo4j_uri,
                user=self.settings.neo4j_user,
                password=self.settings.neo4j_password,
                database=self.settings.neo4j_database,
                templates_path=self.settings.templates_path,
            )
            self.vector_store: VectorStore = PgVectorStore(
                dsn=self.settings.postgres_dsn,
                ef_search=self.settings.pgvector_ef_search,
                expected_dim=self.settings.embedding_dim,
            )
        else:
            self.graph_repo = LocalGraphRepository(
                templates_path=self.settings.templates_path,
                persist_path=self.settings.index_data_dir / "graph.json",
            )
            self.vector_store = LocalVectorStore(persist_dir=self.settings.index_data_dir)
        self.provenance: ProvenanceRegistry = ProvenanceRegistry([], [])
        self.hybrid_retriever: HybridRetriever | None = None
        self.extraction_stats: dict[str, Any] = {}
        self.ingestion_timing_ms: dict[str, float] = {}
        self.ready = False

    def build_indexes(self, *, persist: bool = True) -> dict[str, Any]:
        """Run full reproducible ingestion -> graph extraction -> ER -> embeddings -> index build."""
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        docs, chunks, provenance = run_ingestion(
            raw_dir=self.settings.raw_data_dir,
            normalized_dir=self.settings.normalized_data_dir if persist else None,
            chunks_dir=self.settings.chunks_data_dir if persist else None,
            max_chars=self.settings.chunk_max_chars,
            overlap_chars=self.settings.chunk_overlap_chars,
        )
        ingest_ms = (time.perf_counter() - t0) * 1000.0
        self.provenance = provenance

        t0 = time.perf_counter()
        resolver = EntityResolver(disable_resolution=self.disable_entity_resolution)
        entities, relationships, chunk_entity_map, ext_stats = run_graph_extraction(
            docs, chunks, self.ontology, resolver
        )
        self.graph_repo.clear()
        self.graph_repo.upsert_graph(entities, relationships)
        if persist and isinstance(self.graph_repo, LocalGraphRepository):
            self.graph_repo.save()
        graph_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self.vector_store.upsert_documents(docs)
        vec_records = build_vector_records(chunks, chunk_entity_map)
        texts = [f"{r.section_path}\n{r.text}" for r in vec_records]
        self.embedder.fit(texts)
        embeddings = self.embedder.embed(texts)
        self.vector_store.index(vec_records, embeddings)
        if persist and isinstance(self.vector_store, LocalVectorStore):
            self.vector_store.save()
        if persist and isinstance(self.embedder, TfidfEmbedder):
            self.embedder.save(self.settings.index_data_dir / "tfidf.json")
        embed_ms = (time.perf_counter() - t0) * 1000.0

        vec_ret = VectorRetriever(self.embedder, self.vector_store)
        graph_ret = GraphRetriever(self.graph_repo, self.provenance)
        self.hybrid_retriever = HybridRetriever(vec_ret, graph_ret)
        self.extraction_stats = {
            "chunks_processed": ext_stats.chunks_processed,
            "entities_extracted": ext_stats.entities_extracted,
            "relationships_extracted": ext_stats.relationships_extracted,
            "rejected_invalid": ext_stats.rejected_invalid,
            "quarantined_chunks": len(ext_stats.quarantined_chunks),
            "er_quarantine_pairs": len(resolver.quarantine),
        }
        self.ingestion_timing_ms = {
            "ingestion_ms": round(ingest_ms, 2),
            "graph_extraction_and_write_ms": round(graph_ms, 2),
            "embedding_and_index_ms": round(embed_ms, 2),
            "total_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        }
        self.ready = True
        return self.status()

    def load_local_indexes(self) -> bool:
        """Load pre-baked local index artifacts (e.g. built into the Docker image) for instant startup."""
        if self.settings.backend != "local":
            return False
        if not isinstance(self.graph_repo, LocalGraphRepository) or not isinstance(
            self.vector_store, LocalVectorStore
        ):
            return False

        docs, chunks = load_ingested_artifacts(
            self.settings.normalized_data_dir, self.settings.chunks_data_dir
        )
        if not docs or not chunks:
            return False
        if not self.graph_repo.load():
            return False
        if not self.vector_store.load():
            return False
        if isinstance(self.embedder, TfidfEmbedder):
            if not self.embedder.load(self.settings.index_data_dir / "tfidf.json"):
                return False

        self.provenance = ProvenanceRegistry(docs, chunks)
        vec_ret = VectorRetriever(self.embedder, self.vector_store)
        graph_ret = GraphRetriever(self.graph_repo, self.provenance)
        self.hybrid_retriever = HybridRetriever(vec_ret, graph_ret)
        self.extraction_stats = {"loaded_from_disk": True}
        self.ingestion_timing_ms = {"total_ms": 0.0}
        self.ready = True
        return True

    def check_dependencies(self) -> dict[str, bool]:
        return {
            "graph_backend_ok": self.graph_repo.ping(),
            "vector_backend_ok": self.vector_store.ping(),
        }

    def close(self) -> None:
        self.graph_repo.close()

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "backend": self.settings.backend,
            "embedder": self.embedder.name,
            "llm_model": self.llm.model_name if self.llm else "deterministic-grounded-v1",
            "llm_providers": list_available_providers(self.settings),
            "documents": len(self.provenance.documents),
            "chunks": len(self.provenance.chunks),
            "vectors": self.vector_store.count(),
            "graph": self.graph_repo.stats(),
            "extraction": self.extraction_stats,
            "ingestion_timing_ms": self.ingestion_timing_ms,
        }

    def query(
        self,
        question: str,
        *,
        mode: str = "auto",  # auto | vector | graph | hybrid | hybrid_rerank
        top_k: int = 8,
        access: AccessContext | None = None,
        strip_invalid_citations: bool = True,
        max_hops: int | None = None,
        emit_audit: bool = True,
        llm_provider: str | None = None,
    ) -> QueryResponseBundle:
        if not self.ready or self.hybrid_retriever is None:
            raise RuntimeError("AtlasGraphService is not indexed yet. Call build_indexes() first.")

        t_start = time.perf_counter()
        access_ctx = access or AccessContext(tenant_id=self.settings.default_tenant)
        trace_id = new_trace_id()
        request_id = uuid.uuid4().hex[:12]
        tracer = TraceCollector(trace_id=trace_id)

        # Quick semantic probe for out-of-scope routing only in auto mode
        t_route = time.perf_counter()
        probe_max_sim: float | None = None
        if mode == "auto":
            probe_hits = self.hybrid_retriever.vector_retriever.retrieve(
                question, top_k=1, access=access_ctx
            )
            probe_max_sim = probe_hits[0].score if probe_hits else 0.0
            decision = self.router.route(question, max_vector_similarity=probe_max_sim)
            chosen_route = decision.route
            route_conf = decision.confidence
            template_name = decision.template_name
            detected_entities = decision.detected_entities
        else:
            mapped = {
                "vector": RouteType.VECTOR,
                "graph": RouteType.GRAPH,
                "hybrid": RouteType.HYBRID,
                "hybrid_rerank": RouteType.HYBRID,
            }.get(mode, RouteType.HYBRID)
            decision = self.router.route(question)
            chosen_route = mapped
            route_conf = 1.0
            template_name = decision.template_name
            detected_entities = decision.detected_entities
        router_ms = round((time.perf_counter() - t_route) * 1000.0, 2)

        # Refusal path
        if chosen_route == RouteType.REFUSE:
            msg = "I cannot answer this question based on the authorized corpus."
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            trace = QueryTrace(
                trace_id=trace_id,
                request_id=request_id,
                user_id=access_ctx.user_id,
                tenant_id=access_ctx.tenant_id,
                question=question,
                route="REFUSE",
                route_confidence=route_conf,
                router_latency_ms=router_ms,
                total_latency_ms=total_ms,
                llm_model="router-refusal",
                final_status="ok",
            )
            self.metrics.record_query(
                route="REFUSE",
                status="ok",
                route_confidence=route_conf,
                total_ms=total_ms,
                vector_ms=0.0,
                graph_ms=0.0,
                generation_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                citation_failed=False,
            )
            if emit_audit:
                emit_query_audit(trace, include_raw_question=self.settings.enable_raw_doc_logs)
            return QueryResponseBundle(
                answer=msg,
                route="REFUSE",
                confidence=route_conf,
                citations=[],
                evidence=[],
                graph_paths=[],
                trace_id=trace_id,
                trace=trace,
                refused=True,
            )

        # Execute retrieval mode
        retrieval_mode = chosen_route.value.lower()
        use_rerank = mode == "hybrid_rerank" or (mode == "auto" and self.settings.enable_reranker)
        with tracer.span("retrieval", mode=retrieval_mode):
            res = self.hybrid_retriever.retrieve(
                question,
                mode=retrieval_mode,
                access=access_ctx,
                top_k=top_k,
                template_name=template_name,
                entity_ids=detected_entities if detected_entities else None,
                max_hops=max_hops or self.settings.max_graph_hops,
                use_reranker=use_rerank,
            )

        # Build budgeted provenance-bearing context
        context_text, _n_items = build_grounded_context(
            res.graph_facts,
            res.chunks,
            max_chars=self.settings.max_context_chars,
        )

        # Generate grounded answer (optional per-request provider override: groq | nvidia | munito | auto | deterministic)
        active_llm = (
            resolve_llm_provider(self.settings, override=llm_provider)
            if llm_provider is not None
            else self.llm
        )
        t_gen = time.perf_counter()
        try:
            gen = generate_answer(
                question,
                context_text,
                res.graph_facts,
                res.chunks,
                llm=active_llm,
            )
        except Exception:
            # Graceful operational fallback (Section 21: LLM timeout / error)
            gen = generate_answer(
                question,
                context_text,
                res.graph_facts,
                res.chunks,
                llm=None,
            )
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        # Validate every citation strictly against retrieved evidence & graph provenance
        extra_valid = {f.source_chunk_id for f in res.graph_facts}
        cleaned_answer, citations, cite_val = validate_citations(
            gen.text,
            res.chunks,
            self.provenance,
            extra_valid_chunk_ids=extra_valid,
            strip_invalid=strip_invalid_citations,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        trace = QueryTrace(
            trace_id=trace_id,
            request_id=request_id,
            user_id=access_ctx.user_id,
            tenant_id=access_ctx.tenant_id,
            question=question,
            route=chosen_route.value,
            route_confidence=route_conf,
            vector_candidates=res.vector_candidates,
            vector_latency_ms=res.vector_latency_ms,
            graph_entities=res.graph_entities,
            graph_query_template=res.graph_template,
            graph_latency_ms=res.graph_latency_ms,
            graph_path_count=len(res.graph_paths),
            router_latency_ms=router_ms,
            reranker_latency_ms=res.reranker_latency_ms,
            generation_latency_ms=gen_ms,
            total_latency_ms=total_ms,
            llm_model=gen.model,
            input_tokens=gen.input_tokens,
            output_tokens=gen.output_tokens,
            estimated_cost_usd=round(gen.estimated_cost_usd, 6),
            citation_validation=cite_val,
            final_status="ok",
        )

        self.metrics.record_query(
            route=chosen_route.value,
            status="ok",
            route_confidence=route_conf,
            total_ms=total_ms,
            vector_ms=res.vector_latency_ms,
            graph_ms=res.graph_latency_ms,
            generation_ms=gen_ms,
            input_tokens=gen.input_tokens,
            output_tokens=gen.output_tokens,
            cost_usd=gen.estimated_cost_usd,
            citation_failed=not cite_val.valid,
        )
        if emit_audit:
            emit_query_audit(trace, include_raw_question=self.settings.enable_raw_doc_logs)

        return QueryResponseBundle(
            answer=cleaned_answer,
            route=chosen_route.value,
            confidence=route_conf,
            citations=citations,
            evidence=res.chunks,
            graph_paths=res.graph_paths,
            trace_id=trace_id,
            trace=trace,
            refused=False,
        )

    def get_neighborhood(
        self, entity_id: str, access: AccessContext | None = None, max_hops: int = 2
    ) -> list[GraphPath]:
        ctx = access or AccessContext(tenant_id=self.settings.default_tenant)
        return self.graph_repo.run_template(
            "entity_neighborhood",
            params={"entity_id": entity_id, "max_hops": max_hops, "limit": 50},
            access=ctx,
            documents=self.provenance.documents,
        )
