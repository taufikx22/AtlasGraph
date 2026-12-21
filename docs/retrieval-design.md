# Retrieval & Context Assembly Design

## 1. Query Routing

The router (`app/retrieval/router.py`) maps each question to one of four routes:

- **`VECTOR`**: Narrative policies, SLAs, retention windows, definitions, and timeout/backoff procedures.
- **`GRAPH`**: Dependency chains, ownership, blast radius, CVE fixes, compliance implementers, and aggregations.
- **`HYBRID`**: Multi-modal questions mixing structured relationships with narrative explanations, plus entity comparisons.
- **`REFUSE`**: Unanswerable or out-of-scope questions (unknown CVEs, non-corpus products, PII/financials).

Low-confidence classifications automatically fall back to `HYBRID` rather than guessing a narrow path.

## 2. Parameterized Graph Templates

All graph queries execute through `graph/cypher/templates.yaml`. The router chooses a template name (`vuln_blast_radius`, `reverse_dependencies`, `entity_comparison`, `shortest_path`, etc.) and binds only validated entity IDs, hop bounds (`max_hops <= 4`), and result limits. Arbitrary LLM-generated Cypher is forbidden.

## 3. Symmetric Weighted RRF Fusion

Hybrid retrieval fuses ranked vector and graph provenance chunks by their shared `chunk_id`:

$$\text{RRF}(d) = \sum_{s \in \{\text{vector}, \text{graph}\}} \frac{w_s}{k + \text{rank}_s(d)}$$

We tuned `k=20`, `w_vector=1.0`, `w_graph=1.0` after discovering that `k=60` with `w_graph=1.15` let rank-8 graph chunks outrank rank-1 vector chunks (`1.15/68 > 1.0/61`).

## 4. Context Assembly & Citation Validation

1. Deduplicate graph facts and sort by `(hop, -confidence)`.
2. Format graph results explicitly as `GRAPH FACT (hop N)` with `Source: doc:chunk_id` and `Confidence: ...`.
3. Format passages explicitly as `TEXT EVIDENCE (vector|graph|hybrid)`.
4. Enforce `max_context_chars` budget (`12000` default).
5. Validate every inline `[document_id:chunk_id]` citation against the retrieved evidence set, graph provenance set, and `ProvenanceRegistry`. Unverified citations are stripped or cause full response rejection.
