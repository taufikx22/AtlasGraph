<p align="center">
  <img src="docs/design/atlasgraph-logo.svg" width="56" height="56" alt="AtlasGraph logo" />
</p>

<h1 align="center">AtlasGraph</h1>

<p align="center">
  <strong>Hybrid Knowledge Graph + Vector RAG for enterprise technical documentation</strong><br/>
  Multi-hop retrieval, shared <code>chunk_id</code> provenance, parameterized Cypher templates, strict citation validation, and an honest benchmark comparing GraphRAG against vector-only RAG.
</p>

<p align="center">
  <a href="#benchmark-results">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#deployment">Deployment</a> ·
  <a href="docs/architecture.md">Docs</a>
</p>

---

## Overview

Enterprise knowledge is relational even when it lives in prose—products depend on services, services share libraries, libraries carry CVEs, and subsidiaries own different parts of the stack. Vector-only RAG retrieves semantically similar passages well, but drops off when an answer requires hopping across 2–3 separate documents where the question never names the bridge entity.

**AtlasGraph** pairs a bounded knowledge graph with vector retrieval over a shared, deterministic `chunk_id` provenance layer, served via FastAPI with an interactive diagnostic workbench:

- **Query routing:** classifies requests into `VECTOR`, `GRAPH`, `HYBRID` (Reciprocal Rank Fusion), or `REFUSE` (out-of-scope), falling back to `HYBRID` on low confidence.
- **Safety & grounding:** allows only approved parameterized Cypher templates (no LLM-generated Cypher), enforces document-level ACLs *before* retrieval, and validates every inline `[document_id:chunk_id]` citation.
- **Evaluation-first:** retains vector-only RAG as an explicit baseline and measures retrieval quality, generation grounding, entity resolution, latency, and deliberate failure modes across 60 stratified questions.

```mermaid
flowchart LR
    Q["Question + Role ACL"] --> R["Query Router"]
    R -->|"Policy / SLA"| V["Vector Search (Local / pgvector)"]
    R -->|"Multi-hop / Rel"| G["Parameterized Cypher (Local / Neo4j)"]
    R -->|"Compare / Hybrid"| V
    R -->|"Compare / Hybrid"| G
    V --> M["RRF Merger + Citation Validator"]
    G --> M
    M --> A["Grounded Answer + Provenance + Trace"]
```

---

## Benchmark Results

Measured verbatim from [`evals/reports/latest_report.json`](evals/reports/latest_report.json) via `python scripts/benchmark.py --save-baseline --embedder tfidf` over a **synthetic 30-document technical corpus** (*Meridian Cloud Ecosystem*: 109 chunks, 63 domain entities, 268 domain relationships), **60 stratified questions**, and **40 labeled entity-resolution pairs**. Runs use fixed 384-d unigram+bigram TF-IDF (`local-tfidf`) for deterministic, zero-cost reproducibility; `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`) and `NvidiaEmbedder` plug into the same embedding protocol.

### Recall@8 by Query Class

| Query class | Questions | Vector | Graph | Hybrid (RRF) | Hybrid + Rerank | Auto (Router) | Winner |
|---|---:|---:|---:|---:|---:|---:|---|
| Single hop | 10 | 0.9500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | Graph / Hybrid / Auto |
| Vector-specific (SLAs/policy) | 8 | **1.0000** | 0.7500 | **1.0000** | **1.0000** | **1.0000** | Vector / Hybrid / Auto |
| Two hop | 10 | 0.6150 | **0.7267** | 0.6933 | 0.6933 | **0.7267** | Graph / Auto |
| Three hop | 8 | 0.4000 | **0.5417** | 0.5312 | 0.5312 | **0.5417** | Graph / Auto |
| Aggregation | 6 | 0.6579 | **0.9056** | 0.8151 | 0.8151 | **0.9056** | Graph / Auto |
| Comparison | 5 | 0.9100 | 0.8200 | **0.9200** | **0.9200** | **0.9200** | Hybrid / Auto |
| Hybrid (rel + narrative) | 7 | 0.7214 | 0.7929 | **0.9524** | **0.9524** | **0.9524** | Hybrid / Auto |

### Evidence Coverage by Query Class

| Query class | Vector | Graph | Hybrid (RRF) | Auto (Router) |
|---|---:|---:|---:|---:|
| Single hop | 1.0000 | 0.8000 | 1.0000 | 1.0000 |
| Vector-specific | **1.0000** | 0.0000 | **1.0000** | **1.0000** |
| Two hop | 0.9083 | **1.0000** | **1.0000** | **1.0000** |
| Three hop | 0.5625 | 0.9062 | **0.9375** | 0.9062 |
| Aggregation | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Comparison | **0.9500** | 0.9000 | 0.9000 | 0.9000 |
| Hybrid | 0.8810 | 0.5476 | 0.8690 | 0.8690 |

### Overall Metrics & Latency

| Mode | Recall@8 | MRR | nDCG@8 | Evidence Cov | Citation OK | Refusal Acc | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector` | 0.7481 | 0.8602 | 0.7136 | 0.8981 | 1.0000 | 0.0000 | **0.76** | **1.18** |
| `graph` | 0.7904 | 0.8765 | 0.7522 | 0.7330 | 1.0000 | 0.6667 | 1.25 | 2.46 |
| `hybrid` | 0.8396 | 0.9321 | 0.8224 | **0.9645** | 1.0000 | 0.0000 | 1.43 | 2.34 |
| `hybrid_rerank` | 0.8396 | **0.9630** | **0.8379** | **0.9645** | 1.0000 | 0.0000 | 2.02 | 3.21 |
| `auto` (Router) | **0.8574** | 0.9043 | 0.8145 | 0.9599 | 1.0000 | **1.0000** | 1.58 | 3.13 |

- **Auto router accuracy:** `1.0000` (60/60 on this bounded domain; caveats in [`docs/evaluation.md`](docs/evaluation.md)).
- **Index build time:** `220.42 ms` (`32.48 ms` ingestion, `174.91 ms` extraction + graph write, `13.00 ms` embedding + indexing).
- **Tradeoff:** Vector-only wins pure narrative/SLA lookups at `0.76 ms` p50. Graph-only drops to `0.0000` evidence coverage on `vector_specific` questions because policies live in prose, not triples. Adding graph + router pays off on multi-hop, aggregation (`+0.2477` Recall@8), and hybrid queries (`+0.2310` Recall@8) at `+0.82 ms` local p50 overhead.
- **RRF tuning note:** Asymmetric RRF (`k=60`, `graph_weight=1.15`, `vector_weight=1.0`) allowed rank-8 graph hits to outrank rank-1 vector hits (`1.15/68 > 1.0/61`), dropping `hybrid` coverage on `vector_specific` to `0.5000`. Switching to symmetric RRF (`k=20`, `1.0 / 1.0`) raised overall `hybrid` evidence coverage from `0.8256` to `0.9645` (`+0.1389`).

### Entity Resolution & Deliberate Failure Exercises

| Exercise | Measured Result | Takeaway |
|---|---|---|
| **Entity Resolution** (27 aliases + 13 hard negatives) | With ER: `P=1.0000`, `R=1.0000`, `F1=1.0000`, `0` false merges. Without ER: `F1=0.0000`, `27` false splits. | Hard-negative guards separate `Pulse API ≠ Pulse Billing`, `CoreAuth v1 ≠ CoreAuth v2`, `jwt-verify-lib ≠ jwt-sign-lib`, and `VaultEdge KMS ≠ VaultEdge Agent`. |
| **Ex. 1 — Disable ER** | Domain entities fragmented **63 → 94** (`1.49×`). | Without canonical IDs, entity graphs fragment rapidly. |
| **Ex. 3 — High `top_k` (8 → 30)** | Recall@8 `0.7481` → Recall@30 `0.9435`; MRR unchanged (`0.8602`). | Larger `k` recovers missed docs without improving rank quality. |
| **Ex. 4 — Disable Graph (2-hop & 3-hop)** | Recall@8 **0.6213 → 0.5194 (-0.1019)**; EvCov **0.9722 → 0.7546 (-0.2176)**. | Quantifies where the graph layer adds retrieval value. |
| **Ex. 5 — Inject False Edge** | Injected `SignalGrid AFFECTED_BY CVE-2026-1042` → repeated in answer (`True`). | Extraction confidence, provenance, and evaluation remain mandatory. |
| **Ex. 6 — Broken Citation** | `[doc_999:doc_999_sec_00_chunk_000]` caught and blocked (`action_taken="refused"`). | Validator blocks fabricated or mismatched citations. |
| **ACL Pre-filtering (`doc_029`)** | `engineer`: `False` · `security_admin`: `True`. | Authorization is enforced *before* retrieval in both layers. |

---

## Architecture

- **Shared `chunk_id` provenance:** `{document_id}_sec_{section_ordinal:02d}_chunk_{chunk_ordinal:03d}` links source documents, vector rows, graph edges (`source_chunk_id`), citations, traces, and evaluation records.
- **Parameterized graph queries:** the router selects only from approved templates in [`graph/cypher/templates.yaml`](graph/cypher/templates.yaml); unapproved template names raise `ValueError`.
- **Dual backends behind shared protocols:**
  - `ATLASGRAPH_BACKEND=local`: `LocalGraphRepository` + `LocalVectorStore` (self-contained, loads pre-baked indexes from disk).
  - `ATLASGRAPH_BACKEND=prod`: `Neo4jGraphRepository` (`neo4j+s://`, uniqueness constraints + `MERGE`, fail-closed edge ACLs) + `PgVectorStore` (PostgreSQL 16 + pgvector HNSW, `?sslmode=require`, [`db/migrations/001_init.sql`](db/migrations/001_init.sql)).
- **LLM providers:** deterministic offline synthesizer by default; optional OpenAI-compatible live synthesis with automatic failover across **Groq**, **NVIDIA NIM**, and **Munito (EU)** (`ATLASGRAPH_LLM_PROVIDER=auto`).
- **Observability:** request-scoped `trace_id`, redacted structured JSON audit logs, and Prometheus metrics at `/metrics`.
- **Diagnostic Workbench (`/`):** light-themed 3-tab UI (`Query Explorer`, `Side-by-Side Compare`, `Benchmark Results`) featuring clickable inline citations, a layered node-card SVG **Graph Path Explorer** with pan/zoom, read-only **Parameterized Cypher** viewer, **Latency Waterfall**, and **Security & Audit** inspector.

### Key API Endpoints

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /` | Public | Diagnostic workbench UI |
| `POST /query` | Public when `ATLASGRAPH_PUBLIC_DEMO=true` | Hybrid RAG query (`mode`: `auto \| vector \| graph \| hybrid \| hybrid_rerank`) |
| `GET /graph/neighborhood/{entity_id}` | Public when `ATLASGRAPH_PUBLIC_DEMO=true` | ACL-filtered local graph neighborhood |
| `GET /meta/templates`, `GET /meta/benchmark` | Public when `ATLASGRAPH_PUBLIC_DEMO=true` | Read-only Cypher templates & latest benchmark JSON |
| `GET /health`, `GET /ready`, `GET /metrics` | Public | Liveness, backend readiness probe (`503` if down), Prometheus metrics |
| `/admin/*` | `X-API-Key` (`hmac.compare_digest`) | Ingestion, stats, provider status (`403` in prod if key unset) |

---

## Quick Start

```bash
# 1. Install package with dev/test tools
pip install -e ".[dev]"

# 2. Build normalized docs, chunks, graph, and 384-d vector index
python scripts/ingest.py

# 3. Run the benchmark suite and check the regression gate
python scripts/benchmark.py --save-baseline --embedder tfidf
python -m app.evaluation.regression

# 4. Run the test suite (unit, retrieval, ACL, API contracts, deployment)
python -m pytest -v

# 5. Start the API and workbench
uvicorn app.main:app --reload
# UI: http://localhost:8000 | OpenAPI: /docs | Metrics: /metrics
```

To enable live LLM synthesis locally, copy [`.env.example`](.env.example) to `.env`, set `ATLASGRAPH_LLM_PROVIDER=auto` (or `groq` / `nvidia` / `munito`), and supply your API key(s).

---

## Deployment

### Render (Self-Contained Free-Tier Blueprint)
[`render.yaml`](render.yaml) configures a single free Docker web service using [`docker/api.Dockerfile`](docker/api.Dockerfile). The image bakes the local index at build time (`python scripts/ingest.py`), runs as the unprivileged `atlasgraph` user without PyTorch, binds to `0.0.0.0:${PORT:-8000}`, and passes `healthCheckPath: /ready` with `ATLASGRAPH_PUBLIC_DEMO=true` and zero required secrets. Optional `GROQ_API_KEY`, `NVIDIA_API_KEY`, `MUNITO_API_KEY`, and `ATLASGRAPH_API_KEY` can be added in the Render Dashboard.

### Docker Compose / Managed Databases (`ATLASGRAPH_BACKEND=prod`)
```bash
docker compose -f infra/docker-compose.yml up --build
```
Starts `api` (`:8000`), `postgres` + `pgvector` (`:5432`), `neo4j` (`:7474` / `:7687`), `prometheus` (`:9090`), and `grafana` (`:3000`). The same Docker image supports managed TLS endpoints (`?sslmode=require` and `neo4j+s://`). Full checklist in [`docs/deployment-checklist.md`](docs/deployment-checklist.md).

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — request lifecycle, shared chunk IDs, security controls
- [`docs/ontology.md`](docs/ontology.md) — 10 entity types, 10 relationship types, corpus rationale
- [`docs/retrieval-design.md`](docs/retrieval-design.md) — query routing, RRF fusion, reranking, citation checks
- [`docs/evaluation.md`](docs/evaluation.md) — evaluation methodology, RRF tuning log, limitations
- [`docs/operations.md`](docs/operations.md) — configuration, endpoints, CI regression gate
- [`docs/deployment-checklist.md`](docs/deployment-checklist.md) — Render & Neon/AuraDB deployment guide

---

## Repository Structure

```text
.github/workflows/  # CI (lint, tests) & retrieval regression workflows
app/
├── api/            # FastAPI routes, schemas, constant-time auth dependencies
├── config/         # Pydantic settings & structured JSON logging
├── evaluation/     # Retrieval/generation metrics, benchmark runner, regression gate
├── generation/     # Context builder, prompts, answer synthesis, citation validator
├── graph/          # Ontology schema, Neo4j constraints, ER, extraction, Local/Neo4j repos
├── ingestion/      # Loaders, markdown section parser, stable chunk IDs, provenance
├── llm/            # Groq / NVIDIA NIM / Munito failover + deterministic mode
├── observability/  # Prometheus metrics, trace spans, redacted audit logs
├── retrieval/      # TF-IDF/MiniLM/NVIDIA embeddings, Local/pgvector, graph, router, RRF
├── ui/             # Light-themed 3-tab diagnostic workbench (index.html)
├── models.py       # Shared Pydantic domain models
├── service.py      # AtlasGraphService orchestrator
└── main.py         # FastAPI app, security headers, static design assets
data/               # 30 raw docs & labeled ER pairs (generated indexes gitignored)
db/migrations/      # PostgreSQL + pgvector HNSW schema & ACL indexes
docker/             # api.Dockerfile (baked local index, non-root runtime)
docs/               # Technical docs & design tokens/SVGs (docs/design/)
evals/              # 60-question golden set, baseline, latest benchmark report
graph/              # Bounded ontology YAML & parameterized Cypher templates
infra/              # Docker Compose (prod), Prometheus, Grafana dashboards
scripts/            # build_corpus.py, ingest.py, benchmark.py
tests/              # Unit, integration, retrieval, ACL, API, and deployment tests
render.yaml         # Render Docker Blueprint
```
