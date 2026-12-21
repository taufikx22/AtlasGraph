"""Integration, retrieval, ACL, failure-mode, and FastAPI endpoint tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config.settings import get_settings
from app.main import create_app
from app.models import AccessContext, Relationship, RelationshipType
from app.retrieval.embeddings import TfidfEmbedder
from app.service import AtlasGraphService


@pytest.fixture(scope="module")
def service() -> AtlasGraphService:
    settings = get_settings().model_copy(update={"embedding_provider": "tfidf"})
    svc = AtlasGraphService(settings, embedder=TfidfEmbedder())
    svc.build_indexes(persist=False)
    return svc


@pytest.fixture(scope="module")
def client(service: AtlasGraphService) -> TestClient:
    app = create_app(service=service)
    return TestClient(app)


def test_multihop_graph_traversal_and_provenance(service: AtlasGraphService) -> None:
    res = service.query(
        "Which products are transitively exposed to CVE-2026-1042 through TokenBroker and CoreAuth Service?",
        mode="hybrid",
        top_k=8,
        emit_audit=False,
    )
    assert res.trace.citation_validation is not None
    assert res.trace.citation_validation.valid
    assert len(res.graph_paths) > 0
    low = res.answer.lower()
    assert "atlaspay" in low or "tokenbroker" in low
    assert "jwt-verify-lib" in low


def test_acl_filters_both_vector_and_graph(service: AtlasGraphService) -> None:
    eng = AccessContext(user_id="eng1", tenant_id="meridian", roles=["engineer"])
    adm = AccessContext(user_id="sec1", tenant_id="meridian", roles=["security_admin"])

    eng_res = service.query(
        "What is the BREAKGLASS-ROTATE-ALL protocol in the Zero-Day Response Playbook?",
        mode="hybrid",
        access=eng,
        emit_audit=False,
    )
    adm_res = service.query(
        "What is the BREAKGLASS-ROTATE-ALL protocol in the Zero-Day Response Playbook?",
        mode="hybrid",
        access=adm,
        emit_audit=False,
    )
    assert not any(c.document_id == "doc_029" for c in eng_res.evidence)
    assert any(c.document_id == "doc_029" for c in adm_res.evidence)


def test_unapproved_template_rejected(service: AtlasGraphService) -> None:
    with pytest.raises(ValueError, match="Unapproved"):
        service.graph_repo.run_template(
            "drop_everything_cypher",
            {"entity_id": "product:atlaspay"},
            AccessContext(),
            service.provenance.documents,
        )


def test_injected_false_edge_surfaces_in_graph_mode() -> None:
    settings = get_settings().model_copy(update={"embedding_provider": "tfidf"})
    svc = AtlasGraphService(settings, embedder=TfidfEmbedder())
    svc.build_indexes(persist=False)
    svc.graph_repo.inject_edge(
        Relationship(
            source_entity_id="product:signalgrid",
            target_entity_id="vuln:cve_2026_1042",
            relationship_type=RelationshipType.AFFECTED_BY,
            confidence=0.99,
            source_chunk_id="doc_003_sec_00_chunk_000",
            document_id="doc_003",
        )
    )
    res = svc.query("Which vulnerabilities directly affect SignalGrid?", mode="graph", emit_audit=False)
    assert "cve-2026-1042" in res.answer.lower()


def test_api_endpoints_and_metrics(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True

    resp = client.post(
        "/query",
        json={
            "question": "Which version fixed CVE-2026-1042?",
            "mode": "auto",
            "top_k": 8,
            "debug": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "GRAPH"
    assert "v1.4.5" in data["answer"]
    assert data["trace"]["citation_validation"]["valid"] is True
    assert len(data["citations"]) >= 1

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "atlasgraph_requests_total" in metrics_resp.text
    assert "atlasgraph_request_latency_seconds_bucket" in metrics_resp.text


def test_ui_design_assets_and_graph_contract(client: TestClient) -> None:
    html = client.get("/")
    assert html.status_code == 200
    assert "/static/ui-tokens.css" in html.text
    assert "/favicon.svg" in html.text
    assert "Graph Path Explorer" in html.text
    assert "Parameterized Cypher" in html.text

    css = client.get("/static/ui-tokens.css")
    assert css.status_code == 200
    assert "--bg-canvas: #F8FAFC" in css.text

    fav = client.get("/favicon.svg")
    assert fav.status_code == 200
    assert "image/svg+xml" in fav.headers["content-type"]

    logo = client.get("/static/atlasgraph-logo.svg")
    assert logo.status_code == 200
    assert "AtlasGraph logo" in logo.text

    tpls = client.get("/meta/templates")
    assert tpls.status_code == 200
    assert "vuln_blast_radius" in tpls.json()["templates"]

    bench = client.get("/meta/benchmark")
    assert bench.status_code == 200
    assert "modes" in bench.json()

    # /meta/corpus respects ACL pre-filtering (doc_029 hidden from engineer, visible to security_admin)
    corpus_eng = client.get("/meta/corpus", headers={"X-Roles": "engineer"})
    assert corpus_eng.status_code == 200
    eng_ids = {d["id"] for d in corpus_eng.json()["documents"]}
    assert "doc_029" not in eng_ids
    assert "Product" in corpus_eng.json()["entities_by_type"]

    corpus_adm = client.get("/meta/corpus", headers={"X-Roles": "security_admin"})
    assert corpus_adm.status_code == 200
    assert "doc_029" in {d["id"] for d in corpus_adm.json()["documents"]}

    # Verify /graph/neighborhood contract preserved
    nb = client.get("/graph/neighborhood/product:atlaspay?max_hops=2")
    assert nb.status_code == 200
    nb_data = nb.json()
    assert nb_data["entity_id"] == "product:atlaspay"
    assert isinstance(nb_data["paths"], list)
    assert len(nb_data["paths"]) >= 1
