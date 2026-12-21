"""Admin endpoints protected unconditionally by require_admin_api_key."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_service, require_admin_api_key
from app.llm.providers import list_available_providers
from app.service import AtlasGraphService

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin_api_key)],
)


@router.post("/ingest")
def trigger_ingest(service: AtlasGraphService = Depends(get_service)) -> dict:
    return service.build_indexes(persist=True)


@router.get("/stats")
def stats(service: AtlasGraphService = Depends(get_service)) -> dict:
    return service.status()


@router.get("/providers")
def providers(service: AtlasGraphService = Depends(get_service)) -> dict:
    return {"providers": list_available_providers(service.settings)}


@router.get("/benchmark")
def benchmark_report(service: AtlasGraphService = Depends(get_service)) -> dict:
    path = service.settings.latest_report_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/templates")
def cypher_templates(service: AtlasGraphService = Depends(get_service)) -> dict:
    return {"templates": service.graph_repo.templates}
