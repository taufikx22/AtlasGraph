# AtlasGraph System Architecture

## Core Principle: Shared Chunk Identity

Every source chunk gets a deterministic, content-addressed identifier shared across every layer:

```text
chunk_id = {document_id}_sec_{section_ordinal:02d}_chunk_{chunk_ordinal:03d}
```

Example: `doc_014_sec_02_chunk_000`

This enables bidirectional traversal:

- **Graph → Evidence:** `graph path -> source_chunk_id -> chunk text -> source document -> verified citation`
- **Vector → Neighborhood:** `vector hit -> entity_ids -> graph neighborhood -> multi-hop context`

## Dual-Backend Protocol Architecture

AtlasGraph isolates storage behind clean Python protocols so the **exact same** ingestion, routing, hybrid merging, citation validation, FastAPI routes, and evaluation suite run in two modes:

| Layer | Local Mode (`ATLASGRAPH_BACKEND=local`) | Production Mode (`ATLASGRAPH_BACKEND=prod`) |
|---|---|---|
| **Graph Store** | `LocalGraphRepository` (SQLite/JSON-persisted property graph with template runner) | `Neo4jGraphRepository` (Neo4j 5+, uniqueness constraints, `MERGE`, parameterized Cypher) |
| **Vector Store** | `LocalVectorStore` (NumPy cosine search + exact ACL/metadata filter) | `PgVectorStore` (PostgreSQL + pgvector HNSW index, tunable `ef_search`, ACL filter) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-d) or deterministic TF-IDF/hashing | Same or OpenAI `text-embedding-3-small` |
| **LLM** | Deterministic grounded synthesizer (offline) or Anthropic Claude (`ANTHROPIC_API_KEY`) | Anthropic Claude / OpenAI via provider abstraction |
| **Metrics** | Built-in Prometheus exposition formatter at `/metrics` | Prometheus + Grafana (`infra/docker-compose.yml`) |
| **Tracing** | Request-scoped `trace_id` + structured JSON spans | OpenTelemetry OTLP exporter |

## Request Lifecycle

```mermaid
flowchart TD
    Q["POST /query"] --> Auth["Auth & Tenant ACL Context"]
    Auth --> Trace["Assign trace_id & Start Span"]
    Trace --> Router["Query Router (VECTOR | GRAPH | HYBRID | REFUSE)"]
    Router -->|VECTOR| V["Vector Retrieval (ACL-filtered)"]
    Router -->|GRAPH| ER["Query-Time Entity Resolution"]
    ER --> GT["Parameterized Cypher Template"]
    GT --> G["Graph Traversal (ACL-filtered)"]
    Router -->|HYBRID / Low Confidence| V
    Router -->|HYBRID / Low Confidence| ER
    V --> Merge["Hybrid Context Merger (Dedupe + Budget)"]
    G --> Merge
    Merge --> Rerank["Optional Cross-Signal Reranker"]
    Rerank --> Gen["Grounded Answer Generator"]
    Gen --> Cite["Citation Validator"]
    Cite -->|Pass| Resp["JSON Response + Evidence + Graph Paths + Trace"]
    Cite -->|Invalid Citation| Regen["Strip/Reject & Return Safe Fallback"]
    Regen --> Resp
```

## Security Guarantees

1. **No LLM-generated Cypher:** The router selects from a fixed registry of approved query templates (`graph/cypher/templates.yaml`). Only validated entity IDs, hop bounds, and ACL role lists are bound as parameters.
2. **Pre-retrieval ACL enforcement:** `visibility`, `tenant_id`, and `allowed_roles` filter chunks in vector retrieval *and* filter provenance chunks/documents in graph traversal before any context reaches the LLM.
3. **No raw sensitive logging:** Audit logs record `trace_id`, `route`, `chunk_id`s, entity IDs, latencies, and token counts — never raw document text unless `ATLASGRAPH_ENABLE_RAW_DOC_LOGS=true`.
4. **Verified citations only:** Every `[doc:chunk_id]` claim citation is checked against the exact set of retrieved chunk IDs and existing documents. Unresolvable citations are blocked and surfaced via `citation_validation` status and Prometheus counters.
