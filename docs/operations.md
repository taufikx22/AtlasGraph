# Operations & Deployment Guide

## Environment Modes

| Variable | Local Default | Production Value |
|---|---|---|
| `ATLASGRAPH_BACKEND` | `local` | `prod` (`postgres` + `pgvector` + `neo4j`) |
| `ATLASGRAPH_ENV` | `development` | `production` (disables per-request `roles` override) |
| `ATLASGRAPH_API_KEY` | empty (open in dev) | required secret header `X-API-Key` |
| `ATLASGRAPH_ENABLE_RAW_DOC_LOGS` | `false` | `false` (redacts question/doc text in audit logs) |
| `ATLASGRAPH_EMBEDDING_PROVIDER` | `tfidf` | `st_minilm` or `openai` |
| `ATLASGRAPH_LLM_PROVIDER` | `deterministic` | `anthropic` or `openai` |

## Endpoints

- `GET /` — 4-panel interactive diagnostic UI
- `GET /health` — Liveness probe
- `GET /ready` — Readiness probe with index & graph statistics
- `GET /metrics` — Prometheus text exposition metrics (histograms + counters + gauges)
- `POST /query` — Main RAG query endpoint (`mode`: `auto|vector|graph|hybrid|hybrid_rerank`, `debug`: `bool`)
- `GET /graph/neighborhood/{entity_id}` — ACL-filtered graph neighborhood JSON
- `POST /admin/ingest` — Trigger reproducible re-ingestion & index rebuild
- `GET /admin/stats` — Current graph/vector/extraction summary

## CI Regression Gate

`.github/workflows/eval.yml` runs `scripts/benchmark.py` and `python -m app.evaluation.regression`, failing the build if any protected metric (`hybrid_recall_at_k`, `hybrid_evidence_coverage`, `auto_recall_at_k`, `auto_router_accuracy`, `auto_refusal_accuracy`, `citation_correctness`, `er_f1`) drops more than `0.03` below `evals/baselines/baseline.json`.
