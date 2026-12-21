# Evaluation Methodology & Limitations

## Dataset

- **Corpus:** 30 synthetic Markdown engineering documents (`data/raw/doc_001.md`..`doc_030.md`) producing 109 deterministic chunks, 63 domain entities, and 268 domain relationships.
- **Golden QA set:** 60 stratified questions in `evals/golden.jsonl`:
  - `single_hop` (10), `vector_specific` (8), `two_hop` (10), `three_hop` (8), `aggregation` (6), `comparison` (5), `hybrid` (7), `unanswerable` (6).
- **Entity resolution set:** 40 labeled pairs in `data/eval/entity_resolution_pairs.jsonl` (27 true aliases + 13 hard negative false-merge traps).

## Metrics (Separated: Retrieval vs. Generation)

- **Retrieval:** `Recall@8`, `MRR`, `nDCG@8`, `Evidence Coverage`, `Graph Entity Recall`.
- **Generation:** `Citation Correctness`, `Answer Term Coverage`, `Refusal Accuracy`.
- **Systems:** `p50` / `p95` / `p99` latency, stage latency breakdown, token counts, estimated USD cost.

## Iterative Tuning Log (Real Finding)

| Experiment | `hybrid` Recall@8 | `hybrid` EvCov | `vector_specific` EvCov in `hybrid` | `auto` Router Acc |
|---|---:|---:|---:|---:|
| Initial (`k=60, w_graph=1.15`) | 0.8429 | 0.8256 | 0.5000 | 0.9833 |
| Fixed (`k=20, w_graph=1.00` + cue fix) | 0.8396 | **0.9645** | **1.0000** | **1.0000** |

## Honest Limitations

1. **Synthetic corpus:** Documents and questions were co-designed to stress-test multi-hop relationships, aliases, and false-merge traps. Real-world enterprise corpora contain noisier formatting, OCR artifacts, and conflicting facts.
2. **Router accuracy (`1.0000`):** High accuracy reflects rule coverage over this bounded domain; an open-ended enterprise deployment should pair the router with a calibrated classifier/LLM and keep low-confidence fallback to `HYBRID`.
3. **Rule-based extraction & deterministic generator (local mode):** Live LLM extraction (`LLMExtractor`) and generation (`AnthropicProvider` / `OpenAIProvider`) are implemented but disabled in offline CI to keep benchmarks deterministic and zero-cost.
4. **Vector baseline strength:** Local runs use unigram+bigram TF-IDF (`local-tfidf`) because PyTorch is absent in this environment. Running with `sentence-transformers/all-MiniLM-L6-v2` or `text-embedding-3-small` is recommended for neural baseline comparisons.
