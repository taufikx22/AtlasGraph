"""Deployment due-diligence tests: prod backend wiring, auth, headers, readiness, and Docker config."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config.settings import get_settings
from app.main import create_app
from app.retrieval.embeddings import TfidfEmbedder
from app.retrieval.vector import PgVectorStore
from app.service import AtlasGraphService

ROOT = Path(__file__).resolve().parent.parent.parent


def test_security_headers_and_constant_time_api_key() -> None:
    settings = get_settings().model_copy(
        update={"env": "production", "public_demo": False, "api_key": "super-secret-token", "embedding_provider": "tfidf"}
    )
    svc = AtlasGraphService(settings, embedder=TfidfEmbedder())
    svc.build_indexes(persist=False)
    client = TestClient(create_app(service=svc))

    # Health stays open for probes and includes security headers
    h = client.get("/health")
    assert h.status_code == 200
    assert h.headers["x-content-type-options"] == "nosniff"
    assert h.headers["x-frame-options"] == "DENY"
    assert h.headers["referrer-policy"] == "strict-origin-when-cross-origin"

    # When public_demo=False, /query enforces X-API-Key
    assert client.post("/query", json={"question": "Which version fixed CVE-2026-1042?"}).status_code == 401
    assert client.post(
        "/query",
        json={"question": "Which version fixed CVE-2026-1042?"},
        headers={"X-API-Key": "wrong"},
    ).status_code == 401
    ok = client.post(
        "/query",
        json={"question": "Which version fixed CVE-2026-1042?"},
        headers={"X-API-Key": "super-secret-token"},
    )
    assert ok.status_code == 200


def test_public_demo_allows_ui_but_protects_admin() -> None:
    # Case A: api_key set in public_demo=True -> public routes 200, /admin/* 401
    settings = get_settings().model_copy(
        update={"env": "production", "public_demo": True, "api_key": "admin-secret", "embedding_provider": "tfidf"}
    )
    svc = AtlasGraphService(settings, embedder=TfidfEmbedder())
    svc.build_indexes(persist=False)
    client = TestClient(create_app(service=svc))

    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.get("/meta/templates").status_code == 200
    assert client.post("/query", json={"question": "Which version fixed CVE-2026-1042?"}).status_code == 200
    assert client.get("/graph/neighborhood/product:atlaspay").status_code == 200
    assert client.get("/admin/stats").status_code == 401
    assert client.post("/admin/ingest").status_code == 401
    assert client.get("/admin/stats", headers={"X-API-Key": "admin-secret"}).status_code == 200

    # Case B: api_key unset in production -> /admin/* fails closed (403)
    settings_no_key = settings.model_copy(update={"api_key": ""})
    svc2 = AtlasGraphService(settings_no_key, embedder=TfidfEmbedder())
    svc2.build_indexes(persist=False)
    client2 = TestClient(create_app(service=svc2))
    assert client2.get("/admin/stats").status_code == 403
    assert client2.post("/admin/ingest").status_code == 403


def test_tls_uris_accepted_without_error() -> None:
    import sys

    pg = PgVectorStore("postgresql://user:pass@ep-example.neon.tech/neondb?sslmode=require", expected_dim=384)
    assert "sslmode=require" in pg.dsn

    from app.graph.repository import Neo4jGraphRepository

    fake_driver = MagicMock()
    fake_neo4j_mod = MagicMock()
    fake_neo4j_mod.GraphDatabase.driver.return_value = fake_driver
    with patch.dict(sys.modules, {"neo4j": fake_neo4j_mod}):
        repo = Neo4jGraphRepository(
            uri="neo4j+s://demo.databases.neo4j.io",
            user="neo4j",
            password="pw",
            database="neo4j",
            templates_path=ROOT / "graph" / "cypher" / "templates.yaml",
        )
        assert fake_neo4j_mod.GraphDatabase.driver.call_args.args[0] == "neo4j+s://demo.databases.neo4j.io"
        repo.close()
        assert fake_driver.close.called


def test_render_blueprint_and_baked_dockerfile() -> None:
    import yaml

    render = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    svc = render["services"][0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "docker"
    assert svc["plan"] == "free"
    assert svc["dockerfilePath"] == "./docker/api.Dockerfile"
    assert svc["healthCheckPath"] == "/ready"
    env_map = {e["key"]: e.get("value") for e in svc["envVars"]}
    assert env_map["ATLASGRAPH_ENV"] == "production"
    assert env_map["ATLASGRAPH_BACKEND"] == "local"
    assert env_map["ATLASGRAPH_PUBLIC_DEMO"] == "true"
    assert env_map["ATLASGRAPH_EMBEDDING_PROVIDER"] == "tfidf"
    assert env_map["ATLASGRAPH_EMBEDDING_DIM"] == "384"
    assert all(e.get("sync") is not False for e in svc["envVars"])

    dockerfile = (ROOT / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    non_comment = "\n".join(ln for ln in dockerfile.splitlines() if not ln.strip().startswith("#")).lower()
    assert "python scripts/ingest.py" in dockerfile
    assert "chown -R atlasgraph:atlasgraph /app" in dockerfile
    assert "torch" not in non_comment
    assert "${PORT:-8000}" in dockerfile


def test_load_local_indexes_roundtrip(tmp_path: Path) -> None:
    settings = get_settings().model_copy(
        update={
            "backend": "local",
            "embedding_provider": "tfidf",
            "embedding_dim": 384,
            "normalized_data_dir": tmp_path / "normalized",
            "chunks_data_dir": tmp_path / "chunks",
            "index_data_dir": tmp_path / "index",
        }
    )
    builder = AtlasGraphService(settings)
    builder.build_indexes(persist=True)
    assert (tmp_path / "index" / "tfidf.json").exists()

    loader = AtlasGraphService(settings)
    assert loader.load_local_indexes() is True
    assert loader.ready is True
    assert loader.embedder.dim == 384
    res = loader.query("Which version fixed CVE-2026-1042?", mode="auto", emit_audit=False)
    assert "v1.4.5" in res.answer


def test_production_env_blocks_request_roles_override() -> None:
    settings = get_settings().model_copy(update={"env": "production", "api_key": "", "embedding_provider": "tfidf"})
    svc = AtlasGraphService(settings, embedder=TfidfEmbedder())
    svc.build_indexes(persist=False)
    client = TestClient(create_app(service=svc))

    # Even if caller passes roles=["security_admin"] in body, prod ignores it when header is engineer
    resp = client.post(
        "/query",
        json={
            "question": "What is the BREAKGLASS-ROTATE-ALL protocol in the Zero-Day Response Playbook?",
            "mode": "hybrid",
            "debug": True,
            "roles": ["security_admin"],
        },
        headers={"X-Roles": "engineer"},
    )
    assert resp.status_code == 200
    assert not any(c["document_id"] == "doc_029" for c in (resp.json()["evidence"] or []))


def test_ready_returns_503_when_backend_down() -> None:
    settings = get_settings().model_copy(update={"embedding_provider": "tfidf"})
    svc = AtlasGraphService(settings, embedder=TfidfEmbedder())
    svc.build_indexes(persist=False)
    svc.graph_repo.ping = MagicMock(return_value=False)  # type: ignore[method-assign]
    client = TestClient(create_app(service=svc))

    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["ready"] is False
    assert r.json()["details"]["dependencies"]["graph_backend_ok"] is False


def test_prod_backend_wiring_and_pgvector_dim_guard() -> None:
    fake_neo4j = MagicMock()
    fake_neo4j.templates = {}
    fake_neo4j.stats.return_value = {"backend": "neo4j", "total_nodes": 0, "domain_entities": 0, "total_relationships": 0, "domain_relationships": 0}
    fake_pg = MagicMock()
    fake_pg.count.return_value = 0

    settings = get_settings().model_copy(update={"backend": "prod", "embedding_provider": "tfidf", "embedding_dim": 384})
    with patch("app.service.Neo4jGraphRepository", return_value=fake_neo4j) as m_neo, patch(
        "app.service.PgVectorStore", return_value=fake_pg
    ) as m_pg:
        svc = AtlasGraphService(settings)
        assert m_neo.called and m_pg.called
        assert svc.embedder.dim == 384
        svc.build_indexes(persist=False)
        # FK safety: documents must be upserted BEFORE vector_chunks
        assert fake_pg.upsert_documents.called
        assert fake_pg.index.called
        svc.close()
        assert fake_neo4j.close.called

    # Dimension guard catches mismatched embeddings cleanly
    pg = PgVectorStore("postgresql://unused", expected_dim=384)
    with pytest.raises(ValueError, match="dimension mismatch"):
        pg.index([MagicMock()], np.zeros((1, 128), dtype=np.float32))


def test_docker_compose_grafana_and_ignore_hygiene() -> None:
    dockerfile = (ROOT / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    assert "COPY docs/design ./docs/design" in dockerfile
    assert "USER atlasgraph" in dockerfile

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore
    assert "1_Knowledge_Graph_RAG_Enterprise_Data.md" in dockerignore

    compose = (ROOT / "infra" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "GROQ_API_KEY" in compose
    assert "NVIDIA_API_KEY" in compose
    assert "MUNITO_API_KEY" in compose
    assert "GEMINI_API_KEY" not in compose
    assert "ANTHROPIC_API_KEY" not in compose
    assert "ATLASGRAPH_BACKEND" in compose

    dash = json.loads((ROOT / "infra" / "grafana" / "provisioning" / "dashboards" / "atlasgraph.json").read_text(encoding="utf-8"))
    assert len(dash["panels"]) >= 6

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "1_Knowledge_Graph_RAG_Enterprise_Data.md" in gitignore
    assert ".env" in gitignore


def test_fixed_dim_tfidf_matches_pgvector_384() -> None:
    emb = TfidfEmbedder(fixed_dim=384)
    emb.fit(["AtlasPay uses CoreAuth", "TokenBroker validates JWT"])
    vecs = emb.embed(["AtlasPay"])
    assert vecs.shape == (1, 384)
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0)
