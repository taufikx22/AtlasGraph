"""Full benchmark runner comparing Vector-only, Graph-only, Hybrid, Hybrid+Rerank, and Auto."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.evaluation.dataset import load_er_pairs, load_golden_dataset
from app.evaluation.generation_metrics import (
    answer_term_coverage,
    citation_correctness,
    refusal_score,
)
from app.evaluation.retrieval_metrics import (
    doc_recall_at_k,
    evidence_term_coverage,
    graph_entity_recall,
    mean_reciprocal_rank,
    ndcg_at_k,
)
from app.graph.resolution import EntityResolver, evaluate_entity_resolution
from app.models import AccessContext, Relationship, RelationshipType
from app.service import AtlasGraphService


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((pct / 100.0) * len(s)) - 1))
    return round(s[idx], 2)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def evaluate_mode(
    service: AtlasGraphService,
    questions: list[dict[str, Any]],
    mode: str,
    *,
    top_k: int = 8,
    access: AccessContext | None = None,
) -> dict[str, Any]:
    by_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    latencies: list[float] = []
    vec_latencies: list[float] = []
    graph_latencies: list[float] = []
    total_cost = 0.0
    router_correct = 0
    per_question: list[dict[str, Any]] = []

    for q in questions:
        bundle = service.query(q["question"], mode=mode, top_k=top_k, access=access, emit_audit=False)
        cat = q["category"]
        latencies.append(bundle.trace.total_latency_ms)
        if bundle.trace.vector_latency_ms > 0:
            vec_latencies.append(bundle.trace.vector_latency_ms)
        if bundle.trace.graph_latency_ms > 0:
            graph_latencies.append(bundle.trace.graph_latency_ms)
        total_cost += bundle.trace.estimated_cost_usd

        if mode == "auto" and bundle.route == q["expected_route"]:
            router_correct += 1

        if q["answerable"]:
            doc_ids = [c.document_id for c in bundle.evidence]
            rec = doc_recall_at_k(doc_ids, q["expected_docs"], k=top_k)
            mrr = mean_reciprocal_rank(doc_ids, q["expected_docs"])
            ndcg = ndcg_at_k(doc_ids, q["expected_docs"], k=top_k)
            ev_texts = [c.text for c in bundle.evidence] + [
                f"{f.source_name} {f.relationship_type} {f.target_name}"
                for p in bundle.graph_paths
                for f in p.edges
            ]
            ev_cov = evidence_term_coverage(ev_texts, q["expected_terms"])
            disc_ents = set()
            for p in bundle.graph_paths:
                for n in p.nodes:
                    disc_ents.add(n["id"])
            g_ent_rec = graph_entity_recall(list(disc_ents), q.get("expected_entities", []))
            ans_cov = answer_term_coverage(bundle.answer, q["expected_terms"])
            cite_ok = citation_correctness(bundle.trace.citation_validation)
            ref_ok = refusal_score(True, bundle.refused, bundle.answer)

            for mname, val in (
                ("recall_at_k", rec),
                ("mrr", mrr),
                ("ndcg_at_k", ndcg),
                ("evidence_coverage", ev_cov),
                ("graph_entity_recall", g_ent_rec),
                ("answer_term_coverage", ans_cov),
                ("citation_correctness", cite_ok),
                ("non_refusal_rate", ref_ok),
            ):
                by_cat[cat][mname].append(val)
                by_cat["__overall__"][mname].append(val)
            per_question.append(
                {
                    "id": q["id"],
                    "category": cat,
                    "route": bundle.route,
                    "recall_at_k": round(rec, 3),
                    "mrr": round(mrr, 3),
                    "evidence_coverage": round(ev_cov, 3),
                    "latency_ms": bundle.trace.total_latency_ms,
                }
            )
        else:
            r_ok = refusal_score(False, bundle.refused, bundle.answer)
            by_cat[cat]["refusal_accuracy"].append(r_ok)
            by_cat["__overall_safety__"]["refusal_accuracy"].append(r_ok)
            per_question.append(
                {
                    "id": q["id"],
                    "category": cat,
                    "route": bundle.route,
                    "refusal_accuracy": r_ok,
                    "latency_ms": bundle.trace.total_latency_ms,
                }
            )

    summary_by_category: dict[str, dict[str, float]] = {}
    for cat, metrics_map in by_cat.items():
        if cat.startswith("__"):
            continue
        summary_by_category[cat] = {k: _mean(v) for k, v in metrics_map.items()}

    overall = {k: _mean(v) for k, v in by_cat["__overall__"].items()}
    overall["refusal_accuracy"] = _mean(by_cat["__overall_safety__"]["refusal_accuracy"])
    if mode == "auto":
        overall["router_accuracy"] = round(router_correct / len(questions), 4)

    return {
        "mode": mode,
        "top_k": top_k,
        "overall": overall,
        "by_category": summary_by_category,
        "latency_ms": {
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "p99": _percentile(latencies, 99),
            "mean": _mean(latencies),
            "vector_mean": _mean(vec_latencies),
            "graph_mean": _mean(graph_latencies),
        },
        "total_estimated_cost_usd": round(total_cost, 6),
        "per_question": per_question,
    }


def run_failure_exercises(
    service: AtlasGraphService,
    settings: Settings,
    questions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute the Deliberate Failure Exercises from Section 29 with real measurements."""
    from app.generation.citations import validate_citations
    from app.models import RetrievedChunk

    # Exercise 1: Delete entity resolution -> measure graph fragmentation & multi-hop drop
    no_er_service = AtlasGraphService(
        settings, embedder=service.embedder, disable_entity_resolution=True
    )
    no_er_service.build_indexes(persist=False)
    multi_hop_qs = [q for q in questions if q["category"] in {"two_hop", "three_hop"}]
    with_er = evaluate_mode(service, multi_hop_qs, "graph", top_k=8)
    without_er = evaluate_mode(no_er_service, multi_hop_qs, "graph", top_k=8)

    # Exercise 3: Increase vector top-k dramatically (k=8 vs k=30)
    vec_qs = [q for q in questions if q["answerable"]]
    vec_k8 = evaluate_mode(service, vec_qs, "vector", top_k=8)
    vec_k30 = evaluate_mode(service, vec_qs, "vector", top_k=30)

    # Exercise 4: Disable graph retrieval (vector-only vs hybrid on 2-hop & 3-hop)
    hybrid_mh = evaluate_mode(service, multi_hop_qs, "hybrid", top_k=8)
    vector_mh = evaluate_mode(service, multi_hop_qs, "vector", top_k=8)

    # Exercise 5: Inject a false graph relationship & verify propagation into answer
    injected_rel = Relationship(
        source_entity_id="product:signalgrid",
        target_entity_id="vuln:cve_2026_1042",
        relationship_type=RelationshipType.AFFECTED_BY,
        confidence=0.99,
        source_chunk_id="doc_003_sec_00_chunk_000",
        document_id="doc_003",
        extraction_model="injected-adversarial-test",
    )
    temp_service = AtlasGraphService(settings, embedder=service.embedder)
    temp_service.build_indexes(persist=False)
    temp_service.graph_repo.inject_edge(injected_rel)
    poisoned = temp_service.query(
        "Which vulnerabilities directly affect SignalGrid?", mode="graph", emit_audit=False
    )
    false_edge_repeated = "cve-2026-1042" in poisoned.answer.lower()

    # Exercise 6: Break citation mapping & verify validator blocks it
    dummy_chunk = RetrievedChunk(
        chunk_id="doc_001_sec_00_chunk_000",
        document_id="doc_001",
        section_path="Test",
        text="Test text",
        score=1.0,
    )
    fake_answer = "AtlasPay is owned by FakeCorp [doc_999:doc_999_sec_00_chunk_000]."
    cleaned, cites, cval = validate_citations(
        fake_answer, [dummy_chunk], service.provenance, strip_invalid=False
    )

    # Exercise 7 (bonus): ACL enforcement check (engineer vs security_admin on restricted doc_029)
    eng_res = service.query(
        "What is the BREAKGLASS-ROTATE-ALL protocol in the Zero-Day Response Playbook?",
        mode="hybrid",
        access=AccessContext(user_id="u1", tenant_id="meridian", roles=["engineer"]),
        emit_audit=False,
    )
    sec_res = service.query(
        "What is the BREAKGLASS-ROTATE-ALL protocol in the Zero-Day Response Playbook?",
        mode="hybrid",
        access=AccessContext(user_id="u2", tenant_id="meridian", roles=["security_admin"]),
        emit_audit=False,
    )

    return {
        "exercise_1_no_entity_resolution": {
            "entities_with_er": service.graph_repo.stats()["domain_entities"],
            "entities_without_er": no_er_service.graph_repo.stats()["domain_entities"],
            "fragmentation_ratio": round(
                no_er_service.graph_repo.stats()["domain_entities"]
                / max(1, service.graph_repo.stats()["domain_entities"]),
                2,
            ),
            "multihop_recall_with_er": with_er["overall"]["recall_at_k"],
            "multihop_recall_without_er": without_er["overall"]["recall_at_k"],
            "multihop_evidence_with_er": with_er["overall"]["evidence_coverage"],
            "multihop_evidence_without_er": without_er["overall"]["evidence_coverage"],
        },
        "exercise_3_high_top_k": {
            "k8_recall": vec_k8["overall"]["recall_at_k"],
            "k30_recall": vec_k30["overall"]["recall_at_k"],
            "k8_mrr": vec_k8["overall"]["mrr"],
            "k30_mrr": vec_k30["overall"]["mrr"],
            "k8_p95_ms": vec_k8["latency_ms"]["p95"],
            "k30_p95_ms": vec_k30["latency_ms"]["p95"],
        },
        "exercise_4_graph_disabled_multihop": {
            "vector_only_recall": vector_mh["overall"]["recall_at_k"],
            "hybrid_recall": hybrid_mh["overall"]["recall_at_k"],
            "vector_only_evidence": vector_mh["overall"]["evidence_coverage"],
            "hybrid_evidence": hybrid_mh["overall"]["evidence_coverage"],
            "recall_delta_hybrid_vs_vector": round(
                hybrid_mh["overall"]["recall_at_k"] - vector_mh["overall"]["recall_at_k"], 4
            ),
        },
        "exercise_5_false_edge_injection": {
            "injected_edge": "SignalGrid AFFECTED_BY CVE-2026-1042",
            "generator_repeated_false_fact": false_edge_repeated,
        },
        "exercise_6_broken_citation_blocked": {
            "validator_caught_invalid": not cval.valid,
            "invalid_citations": cval.invalid_citations,
            "action_taken": cval.action_taken,
            "returned_citations_count": len(cites),
            "cleaned_answer": cleaned,
        },
        "exercise_acl_enforcement": {
            "engineer_saw_doc_029": any(c.document_id == "doc_029" for c in eng_res.evidence),
            "security_admin_saw_doc_029": any(c.document_id == "doc_029" for c in sec_res.evidence),
        },
    }


def run_full_benchmark(
    settings: Settings,
    *,
    output_dir: Path,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    service = AtlasGraphService(settings)
    status = service.build_indexes(persist=True)
    questions = load_golden_dataset(settings.golden_eval_path)
    er_pairs = load_er_pairs(settings.eval_data_dir / "entity_resolution_pairs.jsonl")

    er_with = evaluate_entity_resolution(er_pairs, EntityResolver(disable_resolution=False))
    er_without = evaluate_entity_resolution(er_pairs, EntityResolver(disable_resolution=True))

    modes = ["vector", "graph", "hybrid", "hybrid_rerank", "auto"]
    mode_results = {m: evaluate_mode(service, questions, m, top_k=8) for m in modes}
    exercises = run_failure_exercises(service, settings, questions)

    report = {
        "index_status": status,
        "dataset": {
            "total_questions": len(questions),
            "categories": dict(sorted({q["category"]: sum(1 for x in questions if x["category"] == q["category"]) for q in questions}.items())),
            "er_pairs": len(er_pairs),
        },
        "entity_resolution": {
            "with_er": er_with,
            "without_er": er_without,
        },
        "modes": mode_results,
        "failure_exercises": exercises,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if baseline_path is not None:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_summary = {
            "embedder": status["embedder"],
            "hybrid_recall_at_k": mode_results["hybrid"]["overall"]["recall_at_k"],
            "hybrid_evidence_coverage": mode_results["hybrid"]["overall"]["evidence_coverage"],
            "auto_recall_at_k": mode_results["auto"]["overall"]["recall_at_k"],
            "auto_router_accuracy": mode_results["auto"]["overall"]["router_accuracy"],
            "auto_refusal_accuracy": mode_results["auto"]["overall"]["refusal_accuracy"],
            "citation_correctness": mode_results["auto"]["overall"]["citation_correctness"],
            "er_f1": er_with["f1"],
        }
        baseline_path.write_text(json.dumps(baseline_summary, indent=2), encoding="utf-8")

    return report
