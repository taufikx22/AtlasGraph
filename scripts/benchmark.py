"""CLI script running the full AtlasGraph benchmark suite and printing summary tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config.settings import get_settings  # noqa: E402
from app.evaluation.benchmark import run_full_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AtlasGraph benchmark suite.")
    parser.add_argument("--save-baseline", action="store_true", help="Update evals/baselines/baseline.json")
    parser.add_argument("--embedder", choices=["st_minilm", "tfidf"], default=None)
    args = parser.parse_args()

    settings = get_settings()
    if args.embedder:
        settings = settings.model_copy(update={"embedding_provider": args.embedder})

    report = run_full_benchmark(
        settings,
        output_dir=ROOT / "evals" / "reports",
        baseline_path=(ROOT / "evals" / "baselines" / "baseline.json") if args.save_baseline else None,
    )

    print("\n=== INDEX STATUS ===")
    st = report["index_status"]
    print(
        f"Docs: {st['documents']} | Chunks: {st['chunks']} | "
        f"Domain Entities: {st['graph']['domain_entities']} | "
        f"Domain Rels: {st['graph']['domain_relationships']} | "
        f"Embedder: {st['embedder']}"
    )
    print("Ingestion timing (ms):", st["ingestion_timing_ms"])

    print("\n=== ENTITY RESOLUTION (40 labeled pairs) ===")
    for label in ("with_er", "without_er"):
        er = report["entity_resolution"][label]
        print(
            f"{label:12s} P={er['precision']:.4f} R={er['recall']:.4f} F1={er['f1']:.4f} "
            f"false_merges={er['fp_false_merges']} false_splits={er['fn_false_splits']}"
        )

    print("\n=== RECALL@8 BY QUERY CLASS ===")
    cats = ["single_hop", "vector_specific", "two_hop", "three_hop", "aggregation", "comparison", "hybrid"]
    print(f"{'Category':18s} {'Vector':>8s} {'Graph':>8s} {'Hybrid':>8s} {'Hyb+RR':>8s} {'Auto':>8s}")
    for c in cats:
        vals = [report["modes"][m]["by_category"].get(c, {}).get("recall_at_k", 0.0) for m in ("vector", "graph", "hybrid", "hybrid_rerank", "auto")]
        print(f"{c:18s} " + " ".join(f"{v:8.4f}" for v in vals))

    print("\n=== EVIDENCE COVERAGE BY QUERY CLASS ===")
    print(f"{'Category':18s} {'Vector':>8s} {'Graph':>8s} {'Hybrid':>8s} {'Hyb+RR':>8s} {'Auto':>8s}")
    for c in cats:
        vals = [report["modes"][m]["by_category"].get(c, {}).get("evidence_coverage", 0.0) for m in ("vector", "graph", "hybrid", "hybrid_rerank", "auto")]
        print(f"{c:18s} " + " ".join(f"{v:8.4f}" for v in vals))

    print("\n=== OVERALL METRICS & LATENCY ===")
    print(f"{'Mode':15s} {'Recall@8':>9s} {'MRR':>7s} {'nDCG@8':>7s} {'EvCov':>7s} {'CiteOK':>7s} {'Refuse':>7s} {'p50ms':>7s} {'p95ms':>7s}")
    for m in ("vector", "graph", "hybrid", "hybrid_rerank", "auto"):
        ov = report["modes"][m]["overall"]
        lat = report["modes"][m]["latency_ms"]
        print(
            f"{m:15s} {ov['recall_at_k']:9.4f} {ov['mrr']:7.4f} {ov['ndcg_at_k']:7.4f} "
            f"{ov['evidence_coverage']:7.4f} {ov['citation_correctness']:7.4f} "
            f"{ov['refusal_accuracy']:7.4f} {lat['p50']:7.2f} {lat['p95']:7.2f}"
        )
    print(f"Auto Router Accuracy: {report['modes']['auto']['overall']['router_accuracy']:.4f}")

    print("\n=== DELIBERATE FAILURE EXERCISES ===")
    for k, v in report["failure_exercises"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
