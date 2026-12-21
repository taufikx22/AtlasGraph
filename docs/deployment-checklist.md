# Deployment Guide & Due-Diligence Checklist

## 1. Free-Tier 1-Click Deploy on Render (Recommended Demo Path)

AtlasGraph ships with a zero-manual-configuration [`render.yaml`](../render.yaml) Blueprint that deploys in **self-contained `local` mode** on Render's free tier (<512 MB RAM, no PyTorch, no external DBs or required secrets).

1. Push this repository to GitHub (when you are ready).
2. In Render: **New → Blueprint** → select your GitHub repo → click **Apply**.
3. Render builds [`docker/api.Dockerfile`](../docker/api.Dockerfile), which runs `python scripts/ingest.py` at image build time to bake deterministic 384-d `tfidf` vectors and the graph snapshot owned by the unprivileged `atlasgraph` user.
4. On boot, the server loads the pre-baked index from disk (`load_local_indexes()`), binds to `0.0.0.0:${PORT:-8000}`, and passes Render's `healthCheckPath: /ready`.
5. Public visitors can immediately use `/`, `/query`, `/graph/neighborhood/{entity_id}`, `/meta/templates`, `/meta/benchmark`, `/health`, `/ready`, and `/metrics` in deterministic offline mode (`ATLASGRAPH_PUBLIC_DEMO=true`).
6. `/admin/*` stays locked down: returns `403` when `ATLASGRAPH_API_KEY` is unset in production, or `401` on missing/wrong `X-API-Key` when set (checked via `hmac.compare_digest`).

### Optional Render Dashboard Env Vars
Add these anytime without changing `render.yaml`:
- `ATLASGRAPH_API_KEY` — enables authenticated access to `/admin/*` (and `/query` if you also set `ATLASGRAPH_PUBLIC_DEMO=false`).
- `GROQ_API_KEY` (with `ATLASGRAPH_LLM_PROVIDER=groq` or `auto`) — live fast synthesis (`openai/gpt-oss-120b`).
- `NVIDIA_API_KEY` — optional failover (`qwen/qwen4-35b-a3b`).
- `MUNITO_API_KEY` — optional EU failover (`deepseek-ai/deepseek-v4-flash`).

---

## 2. Optional Production-DB Mode (Docker Compose / Neon + AuraDB)

The same Docker image retains `neo4j`, `psycopg[binary]`, and `pgvector` so you can switch to durable managed services with env vars only:

```bash
# Local full stack via Docker Compose (requires Docker Desktop)
docker compose -f infra/docker-compose.yml up --build
```

For managed cloud services (e.g. **Neon/Supabase pgvector** + **Neo4j AuraDB**), set:

| Variable | Example Value | Notes |
|---|---|---|
| `ATLASGRAPH_ENV` | `production` | Disables request `roles` override |
| `ATLASGRAPH_BACKEND` | `prod` | Instantiates `Neo4jGraphRepository` + `PgVectorStore` |
| `ATLASGRAPH_POSTGRES_DSN` | `postgresql://user:pass@host/db?sslmode=require` | TLS `?sslmode=require` preserved natively by `psycopg` |
| `ATLASGRAPH_NEO4J_URI` | `neo4j+s://xxxx.databases.neo4j.io` | TLS `neo4j+s://` handled natively by official `neo4j` driver |
| `ATLASGRAPH_NEO4J_USER` / `PASSWORD` | AuraDB credentials | Stored as platform secrets |
| `ATLASGRAPH_EMBEDDING_PROVIDER` | `tfidf` (fixed 384-d) or `st_minilm` (384-d) | Must match `db/migrations/001_init.sql` `vector(384)` |
| `ATLASGRAPH_API_KEY` | Strong random secret | Required for `/admin/*` |

> **NVIDIA embeddings note:** Probed against the configured account during due diligence: `nvidia/llama-3.2-nv-embedqa-1b-v1`, `embed-qa-4`, `nv-embedqa-mistral-7b-v2`, and `snowflake/arctic-embed-l` returned HTTP `404`, and `nvidia/nemotron-3.5-embed-1b` returned HTTP `400` (`DEGRADED`). Use `tfidf` (fixed 384-d) or `st_minilm` (`all-MiniLM-L6-v2`, 384-d) until your account enables a healthy embedding endpoint and update `db/migrations/001_init.sql` to match its dimension.

---

## Pre-Flight Due-Diligence Status

| Item | Status | Notes |
|---|---|---|
| Local index baked into Docker image | **Done** | `python scripts/ingest.py` runs during `docker build`, owned by `atlasgraph` |
| Fast disk reload (`load_local_indexes()`) | **Done** | Persists & reloads `tfidf.json`, `graph.json`, `embeddings.npy`, `records.json` |
| Public demo UI vs. locked `/admin/*` | **Done** | `ATLASGRAPH_PUBLIC_DEMO=true`; `/admin/*` guarded by `require_admin_api_key` |
| Read-only UI metadata routes | **Done** | `/meta/templates` & `/meta/benchmark` keep UI free of `401` errors |
| `ATLASGRAPH_BACKEND=prod` + TLS URIs | **Done** | Supports `?sslmode=require` (pgvector) and `neo4j+s://` (AuraDB) |
| FK-safe Postgres `documents` upsert + dim guard | **Done** | `upsert_documents()` runs before `vector_chunks`; checks dim == 384 |
| `Neo4jGraphRepository` triple + `Path` parsing | **Done** | Fail-closed ACL filtering on every edge |
| Security headers + constant-time API key | **Done** | `hmac.compare_digest`, `nosniff`, `DENY`, `strict-origin-when-cross-origin` |
| `/ready` probe returns `503` when down | **Done** | Calls `graph_repo.ping()` & `vector_store.ping()` |
| `.dockerignore` & `.gitignore` hygiene | **Done** | Excludes `.env`, `*.zip`, `data/index`, `1_Knowledge_Graph_RAG_Enterprise_Data.md` |
| Grafana dashboard provisioning | **Done** | `infra/grafana/provisioning/dashboards/atlasgraph.json` |
