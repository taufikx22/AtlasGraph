"""Public read-only metadata endpoints powering the diagnostic workbench UI."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_service, require_api_key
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
