"""Unit tests for deterministic ingestion, chunk IDs, ontology validation, ER, router, and citations."""

from __future__ import annotations

from pathlib import Path

from app.config.settings import get_settings
from app.generation.citations import validate_citations
from app.graph.resolution import EntityResolver, evaluate_entity_resolution, normalize_name
from app.graph.schema import load_ontology
from app.ingestion.chunking import make_chunk_id
from app.ingestion.pipeline import run_ingestion
from app.ingestion.provenance import ProvenanceRegistry
from app.models import Chunk, Document, RetrievedChunk, RouteType
from app.retrieval.router import QueryRouter
from app.evaluation.dataset import load_er_pairs


def test_deterministic_chunk_ids() -> None:
    settings = get_settings()
    docs1, chunks1, _ = run_ingestion(settings.raw_data_dir)
    docs2, chunks2, _ = run_ingestion(settings.raw_data_dir)
    assert len(docs1) == len(docs2) == 30
    assert [c.id for c in chunks1] == [c.id for c in chunks2]
    assert [c.content_hash for c in chunks1] == [c.content_hash for c in chunks2]
    assert make_chunk_id("doc_005", 2, 0) == "doc_005_sec_02_chunk_000"


def test_ontology_validation() -> None:
    settings = get_settings()
    ont = load_ontology(settings.ontology_path)
    assert ont.validate_entity_type("Service")
    assert not ont.validate_entity_type("RandomOpenDomainType")
    ok, _ = ont.validate_relationship("DEPENDS_ON", "Product", "Service")
    assert ok
    bad, _ = ont.validate_relationship("OWNS", "Vulnerability", "Company")
    assert not bad
    bad_rel, _ = ont.validate_relationship("INVENTED_REL", "Service", "Service")
    assert not bad_rel


def test_entity_resolution_aliases_and_false_merge_guards() -> None:
    settings = get_settings()
    resolver = EntityResolver()
    pairs = load_er_pairs(settings.eval_data_dir / "entity_resolution_pairs.jsonl")
    metrics = evaluate_entity_resolution(pairs, resolver)
    assert metrics["fp_false_merges"] == 0, f"Unexpected false merges: {metrics['errors']}"
    assert metrics["precision"] == 1.0
    assert metrics["recall"] >= 0.90

    # Specific hard-negative traps
    same, _, _ = resolver.predict_same_entity("Pulse API", "Service", "Pulse Billing", "Service")
    assert not same
    same, _, _ = resolver.predict_same_entity("CoreAuth v1", "Service", "CoreAuth v2", "Service")
    assert not same
    same, _, _ = resolver.predict_same_entity("jwt-verify-lib", "Component", "jwt-sign-lib", "Component")
    assert not same
    same, _, _ = resolver.predict_same_entity("VaultEdge KMS", "Product", "VaultEdge Agent", "Component")
    assert not same
    assert normalize_name("PCI-DSS 4.0") == normalize_name("PCI DSS 4.0")


def test_query_router_classes() -> None:
    router = QueryRouter()
    assert router.route("What is the retry backoff policy for CoreAuth Service?").route == RouteType.VECTOR
    assert router.route("Which products depend on a service operated by Stratos Security GmbH?").route == RouteType.GRAPH
    assert router.route("Compare jwt-verify-lib and jwt-sign-lib including CVE-2026-1042.").route == RouteType.HYBRID
    assert router.route("What was Meridian Cloud Corp's Q4 2025 net revenue?").route == RouteType.REFUSE
    assert router.route("Does CVE-2029-9999 affect HyperMesh Gateway?").route == RouteType.REFUSE


def test_citation_validator_blocks_fabricated_citations() -> None:
    doc = Document(id="doc_001", source_uri="x", title="T", content_hash="h")
    ch = Chunk(
        id="doc_001_sec_00_chunk_000",
        document_id="doc_001",
        ordinal=0,
        section_path="Intro",
        text="Meridian owns AtlasPay.",
        token_count=3,
        content_hash="h2",
    )
    prov = ProvenanceRegistry([doc], [ch])
    ret = [RetrievedChunk(chunk_id=ch.id, document_id=doc.id, section_path="Intro", text=ch.text, score=0.9)]

    # Valid citation passes
    _, cites, val = validate_citations(f"Fact [{doc.id}:{ch.id}].", ret, prov)
    assert val.valid
    assert len(cites) == 1

    # Fabricated citation is caught and blocked
    cleaned, cites_bad, val_bad = validate_citations(
        "Hallucinated fact [doc_999:doc_999_sec_00_chunk_000].",
        ret,
        prov,
        strip_invalid=False,
    )
    assert not val_bad.valid
    assert val_bad.action_taken == "refused"
    assert len(cites_bad) == 0
    assert "blocked" in cleaned.lower()

    # Mismatched document_id for a real chunk_id is caught
    _, _, val_mismatch = validate_citations(f"Wrong doc [doc_002:{ch.id}].", ret, prov)
    assert not val_mismatch.valid


def test_llm_providers_exclude_gemini() -> None:
    from app.llm.providers import list_available_providers

    settings = get_settings()
    provs = list_available_providers(settings)
    names = [p["name"] for p in provs]
    assert names == ["deterministic", "groq", "nvidia", "munito"]
    assert "gemini" not in names
