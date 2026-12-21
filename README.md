<p align="center">
  <img src="docs/design/atlasgraph-logo.svg" width="56" height="56" alt="AtlasGraph logo" />
</p>

<h1 align="center">AtlasGraph</h1>

<p align="center">
  <strong>Hybrid Knowledge Graph + Vector RAG for enterprise technical documentation</strong><br/>
  Multi-hop retrieval, shared <code>chunk_id</code> provenance, parameterized Cypher templates, strict citation validation, and an honest benchmark comparing GraphRAG against vector-only RAG.
</p>

<p align="center">
  <a href="#measured-benchmark-results-60-questions-30-documents-109-chunks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/deployment-checklist.md">Deployment Guide</a>
</p>

---

## What is AtlasGraph?

Enterprise knowledge is relational even when it lives in prose—products depend on services, services share libraries, libraries carry CVEs, and subsidiaries own different pieces of the stack. Standard vector-only RAG finds semantically similar passages well, but struggles when answering a question requires hopping across 2–3 separate documents where the question never names the bridge entity.

**AtlasGraph** pairs a bounded **knowledge graph** with **vector retrieval** over a shared, deterministic `chunk_id` provenance layer, exposed through a FastAPI service and an interactive diagnostic workbench:

- **Routes each question** to `VECTOR`, `GRAPH`, `HYBRID` (Reciprocal Rank Fusion), or `REFUSE` (out-of-scope), with low-confidence fallback to `HYBRID`.
- **Blocks unsafe graph queries & hallucinations:** uses only approved parameterized Cypher templates (no LLM-generated Cypher), enforces document-level ACLs *before* retrieval, and validates every inline `[document_id:chunk_id]` citation.
- **Ships benchmark-first:** keeps vector-only RAG as an explicit baseline and measures quality, latency, entity resolution, and failure modes across 60 stratified questions.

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

**Core thesis:** Don't adopt GraphRAG for hype. *Investigate where vector-only retrieval breaks down, build a graph-plus-vector architecture around those failure modes, and measure whether the added complexity actually pays off.*

> **Transparency note:** All numbers below are generated verbatim from `evals/reports/latest_report.json` by running `python scripts/benchmark.py --save-baseline --embedder tfidf` over a **synthetic, self-contained 30-document enterprise technical corpus** ("Meridian Cloud Ecosystem") with 60 stratified questions and 40 labeled entity-resolution pairs. The local run uses fixed 384-d sublinear unigram+bigram TF-IDF cosine retrieval (`local-tfidf`) because PyTorch is not installed in the current environment; `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`) and `NvidiaEmbedder`, plus `Neo4jGraphRepository` (`neo4j+s://`) and `PgVectorStore` (HNSW, `?sslmode=require`), are implemented behind the same protocols.

---

## Measured Benchmark Results (60 Questions, 30 Documents, 109 Chunks)

### Recall@8 by Query Class

| Query class | Count | Vector | Graph | Hybrid (RRF) | Hybrid + Rerank | Auto (Router) | Winner |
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

- **Auto Router Accuracy:** `1.0000` (60/60 on the stratified benchmark; caveats noted in [`docs/evaluation.md`](docs/evaluation.md)).
- **Index Build Cost (local):** `220.42 ms` total (`32.48 ms` ingestion, `174.91 ms` extraction + graph write, `13.00 ms` embedding + vector index) producing **63 domain entities** and **268 domain relationships**.
- **LLM cost (local deterministic mode):** `$0.00`. Setting `ATLASGRAPH_LLM_PROVIDER=auto` (or `groq` / `nvidia` / `munito`) enables live synthesis with failover (`openai/gpt-oss-120b` → `qwen/qwen4-35b-a3b` → `deepseek-ai/deepseek-v4-flash`) and tracks per-query token counts and estimated USD cost. Gemini is intentionally excluded.

---

## Key Tradeoff & Recommendation

- **Use vector-only** for pure policy, SLA, retention, and narrative wording lookups (`vector_specific`: `1.0000` recall and `1.0000` evidence coverage at `0.76 ms` p50).
- **Graph-only hurts** narrative questions (`0.0000` evidence coverage on `vector_specific`) because policies live in prose, not triples.
- **Add the graph + router** for multi-hop blast radius (`two_hop`, `three_hop`), aggregation (`+0.2477` Recall@8 over vector), and hybrid queries (`+0.2310` Recall@8 over vector). On this corpus, routing adds `~0.82 ms` p50 latency locally and pays for itself whenever cross-document relationship hops are required.
- **Real bug caught by benchmarking:** Initial asymmetric RRF (`k=60`, `graph_weight=1.15`, `vector_weight=1.0`) let rank-8 graph hits outrank rank-1 vector hits (`1.15/68 > 1.0/61`), dropping `hybrid` evidence coverage on `vector_specific` to `0.5000`. Switching to symmetric RRF (`k=20`, `1.0 / 1.0`) raised overall `hybrid` evidence coverage from `0.8256` to `0.9645` (`+0.1389`).

---

## Entity Resolution & Deliberate Failure Exercises

| Exercise | Measured Result | Engineering Takeaway |
|---|---|---|
| **Entity Resolution** (40 pairs: 27 aliases + 13 false-merge traps) | With ER: `P=1.0000`, `R=1.0000`, `F1=1.0000`, `0` false merges. Without ER: `F1=0.0000`, `27` false splits. | Hard-negative guards block `Pulse API ≠ Pulse Billing`, `CoreAuth v1 ≠ CoreAuth v2`, `jwt-verify-lib ≠ jwt-sign-lib`, and `VaultEdge KMS ≠ VaultEdge Agent`. |
| **Ex. 1 — Disable ER** | Domain entities fragmented **63 → 94** (`1.49×`); multi-hop Recall@8 `0.6444 → 0.6398`. | Without canonical IDs, graph fragments and maintenance explodes. |
| **Ex. 3 — High `top_k` (8 → 30)** | Recall@8 `0.7481` → Recall@30 `0.9435`; MRR unchanged (`0.8602`); p95 `1.57 ms`. | Expanding `k` recovers missed docs without improving ranking quality or context noise. |
| **Ex. 4 — Disable Graph (2-hop & 3-hop)** | Recall@8 **0.6213 → 0.5194 (-0.1019)**; Evidence Coverage **0.9722 → 0.7546 (-0.2176)**. | Core justification for the graph layer on relational queries. |
| **Ex. 5 — Inject False Edge** | Injected `SignalGrid AFFECTED_BY CVE-2026-1042` → **repeated in answer (`True`)**. | The graph is not infallible truth; extraction confidence, provenance, and evaluation remain mandatory. |
| **Ex. 6 — Broken Citation** | `[doc_999:doc_999_sec_00_chunk_000]` **caught & blocked** (`action_taken="refused"`, `0` citations returned). | Validator prevents hallucinated or mismatched `document_id:chunk_id` citations. |
| **ACL Pre-filtering (`doc_029`)** | `engineer` saw `doc_029`: **`False`**. `security_admin` saw `doc_029`: **`True`**. | Authorization is enforced *before* retrieval in both vector and graph layers—never delegated to the LLM. |

---

## Architecture Highlights

- **Shared chunk ID contract:** `{document_id}_sec_{section_ordinal:02d}_chunk_{chunk_ordinal:03d}` links source documents, vector rows, graph edge provenance (`source_chunk_id`), citations, traces, and evaluation records.
- **No LLM-generated Cypher:** The router selects only from approved parameterized templates in [`graph/cypher/templates.yaml`](graph/cypher/templates.yaml). Unapproved template names raise `ValueError`.
- **Dual-backend protocols:**
  - Local offline: `LocalGraphRepository` + `LocalVectorStore` (zero external services needed).
  - Production: `Neo4jGraphRepository` (uniqueness constraints + `MERGE`) + `PgVectorStore` (PostgreSQL 16 + pgvector HNSW, [`db/migrations/001_init.sql`](db/migrations/001_init.sql)).
- **Observability:** Request-scoped `trace_id`, structured JSON audit logs (redacting raw questions/docs by default), and Prometheus exposition metrics at `/metrics`.
- **Editorial Light Bento diagnostic workbench:** Served at `/` with left control rail, `Query Explorer` (clickable inline citations, layered node-card **Graph Path Explorer** with pan/zoom, approved **Parameterized Cypher** panel, **Latency Waterfall**, and **Security & Audit** inspector), `Side-by-Side Compare` (`Auto` vs `Vector`), and live `Benchmark Results`.
- **Auth & demo safety:** `ATLASGRAPH_PUBLIC_DEMO=true` keeps `/`, `/query`, `/graph/neighborhood/{entity_id}`, `/meta/*`, `/health`, `/ready`, and `/metrics` publicly usable while `/admin/*` stays locked down by `ATLASGRAPH_API_KEY` (constant-time `hmac.compare_digest`, fail-closed `403` in production if unset).
- **Automated tests:** `22 passed` across unit, retrieval, ACL, failure-mode, API contract, and deployment due-diligence checks.

See full design & deployment docs:
- [`docs/ontology.md`](docs/ontology.md) — 10 entity types, 10 relationship types, corpus rationale
- [`docs/architecture.md`](docs/architecture.md) — Request lifecycle, shared chunk IDs, security controls
- [`docs/retrieval-design.md`](docs/retrieval-design.md) — Routing, RRF tuning, reranking, citation checks
- [`docs/evaluation.md`](docs/evaluation.md) — Methodology, RRF postmortem, limitations
- [`docs/operations.md`](docs/operations.md) — Local dev, endpoints, CI regression gate
- [`docs/deployment-checklist.md`](docs/deployment-checklist.md) — 1-click Render Blueprint & optional Neon/AuraDB `prod` setup

---

## Quick Start

```bash
# 1. Run reproducible ingestion (writes data/normalized, data/chunks, data/index)
python scripts/ingest.py

# 2. Run the full benchmark suite & update baseline
python scripts/benchmark.py --save-baseline --embedder tfidf

# 3. Check CI regression gate against evals/baselines/baseline.json
python -m app.evaluation.regression

# 4. Run unit, retrieval, ACL, failure-mode, and FastAPI tests
python -m pytest -v

# 5. Start the API + Editorial Light Bento workbench
uvicorn app.main:app --reload
# Open http://localhost:8000 (UI), /docs (OpenAPI), /metrics (Prometheus)
```

### 1-Click Free-Tier Deploy (Render Blueprint — Zero Required Secrets)

[`render.yaml`](render.yaml) deploys AtlasGraph as a free Docker web service in self-contained `local` mode (<512 MB RAM, no PyTorch, baked local index built during `docker build`):

1. Push the repository to GitHub (after reviewing locally).
2. On Render: **New → Blueprint** → pick the repo → **Apply**.
3. Opens live at `/` with `/query`, `/graph/neighborhood/{entity_id}`, `/meta/templates`, `/meta/benchmark`, `/health`, `/ready`, and `/metrics` publicly usable (`ATLASGRAPH_PUBLIC_DEMO=true`), while `/admin/*` stays locked down by `ATLASGRAPH_API_KEY`.
4. Optionally add `GROQ_API_KEY`, `NVIDIA_API_KEY`, or `MUNITO_API_KEY` (and `ATLASGRAPH_LLM_PROVIDER=auto`) in the Render Dashboard.

### Optional Production-DB Mode (Docker Compose / Neon + AuraDB)

```bash
docker compose -f infra/docker-compose.yml up --build
```

Services: `api` (`:8000`), `postgres` + `pgvector` (`:5432`), `neo4j` (`:7474` / `:7687`), `prometheus` (`:9090`), `grafana` (`:3000`). The same image supports TLS URIs (`?sslmode=require` and `neo4j+s://`) when `ATLASGRAPH_BACKEND=prod`. See [`docs/deployment-checklist.md`](docs/deployment-checklist.md).

### Optional Live LLM Mode

Copy `.env.example` to `.env`, set `ATLASGRAPH_LLM_PROVIDER=auto` (fails over `groq -> nvidia -> munito`), and configure `GROQ_API_KEY`, `NVIDIA_API_KEY`, and/or `MUNITO_API_KEY`. Gemini is intentionally excluded. Never commit `.env` or API keys.

---

## Repository Structure

```text
app/
├── api/            # FastAPI routes (/health, /ready, /query, /metrics, /graph, /meta, /admin)
├── config/         # Pydantic settings (.env loader, public_demo) & structured JSON logging
├── evaluation/     # Retrieval/generation metrics, benchmark runner, CI regression gate
├── generation/     # Context builder, prompts, answer synthesis, citation validator
├── graph/          # Ontology schema, Neo4j constraints, ER, extraction, Local/Neo4j repos
├── ingestion/      # Loaders, markdown section parser, stable chunk IDs, provenance
├── llm/            # Groq / NVIDIA NIM / Munito (EU) failover + deterministic offline mode
├── observability/  # Prometheus metrics exporter, trace spans, redacted audit events
├── retrieval/      # TF-IDF/MiniLM/NVIDIA embeddings, Local/pgvector, graph, router, RRF, reranker
├── ui/             # Light-themed 3-tab diagnostic workbench (index.html)
├── models.py       # Shared Pydantic domain models
├── service.py      # AtlasGraphService orchestrator (local baked reload + prod switching)
└── main.py         # FastAPI app, security headers, static design asset routes
data/               # 30 raw docs, labeled ER pairs (generated local indexes gitignored)
db/migrations/      # PostgreSQL + pgvector HNSW schema + ACL indexes
docker/             # Lightweight api.Dockerfile (bakes local index at build time)
docs/               # Architecture, ontology, retrieval, evaluation, operations, deploy checklist, design/
evals/              # 60-question golden set, baseline snapshot, latest benchmark report
graph/              # Bounded ontology YAML + parameterized Cypher templates YAML
infra/              # Docker Compose (prod), Prometheus, Grafana dashboards
scripts/            # build_corpus.py, ingest.py, benchmark.py
tests/              # Unit, integration, retrieval, ACL, API contract, deployment tests
render.yaml         # 1-click free-tier Render Docker Blueprint
```
