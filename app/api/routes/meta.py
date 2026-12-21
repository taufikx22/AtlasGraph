"""Public read-only metadata endpoints powering the diagnostic workbench UI."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_access_context, get_service, require_api_key
from app.models import AccessContext
from app.service import AtlasGraphService

router = APIRouter(prefix="/meta", tags=["meta"], dependencies=[Depends(require_api_key)])


@router.get("/templates")
def public_cypher_templates(service: AtlasGraphService = Depends(get_service)) -> dict:
    """Return read-only approved parameterized Cypher templates for UI transparency."""
    return {"templates": service.graph_repo.templates}


@router.get("/benchmark")
def public_benchmark_report(service: AtlasGraphService = Depends(get_service)) -> dict:
    """Return the latest measured benchmark report JSON for the Benchmark Results tab."""
    path = service.settings.latest_report_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/corpus")
def public_corpus_guide(
    service: AtlasGraphService = Depends(get_service),
    access: AccessContext = Depends(get_access_context),
) -> dict:
    """Return ACL-filtered documents and domain entities so visitors know what to ask."""
    docs = [
        {
            "id": d.id,
            "title": d.title,
            "document_type": d.document_type,
            "published_at": d.published_at,
            "visibility": d.visibility,
        }
        for d in sorted(service.provenance.documents.values(), key=lambda x: x.id)
        if access.can_access(d.tenant_id, d.visibility, d.allowed_roles)
    ]

    entities_by_type: dict[str, list[dict[str, str]]] = {}
    graph_entities = getattr(service.graph_repo, "entities", {})
    for ent in sorted(graph_entities.values(), key=lambda e: (e.entity_type.value, e.canonical_name)):
        if ent.entity_type.value in {"Document", "Version"}:
            continue
        entities_by_type.setdefault(ent.entity_type.value, []).append(
            {"id": ent.id, "name": ent.canonical_name, "type": ent.entity_type.value}
        )

    return {"documents": docs, "entities_by_type": entities_by_type}
