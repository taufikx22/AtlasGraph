"""Query and graph neighborhood endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_access_context, get_service, require_api_key
from app.api.schemas import QueryRequest, QueryResponse
from app.models import AccessContext
from app.service import AtlasGraphService

router = APIRouter(tags=["query"], dependencies=[Depends(require_api_key)])


@router.post("/query", response_model=QueryResponse)
def query_endpoint(
    payload: QueryRequest,
    service: AtlasGraphService = Depends(get_service),
    access: AccessContext = Depends(get_access_context),
) -> QueryResponse:
    effective_access = access
    if payload.roles and service.settings.env != "production":
        effective_access = AccessContext(
            user_id=access.user_id,
            tenant_id=access.tenant_id,
            roles=payload.roles,
        )
    try:
        bundle = service.query(
            payload.question,
            mode=payload.mode,
            top_k=payload.top_k,
            access=effective_access,
            llm_provider=payload.llm_provider,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QueryResponse(
        answer=bundle.answer,
        route=bundle.route,
        confidence=bundle.confidence,
        citations=bundle.citations,
        trace_id=bundle.trace_id,
        refused=bundle.refused,
        evidence=bundle.evidence if payload.debug else None,
        graph_paths=bundle.graph_paths if payload.debug else None,
        trace=bundle.trace if payload.debug else None,
    )


@router.get("/graph/neighborhood/{entity_id}")
def graph_neighborhood(
    entity_id: str,
    max_hops: int = 2,
    service: AtlasGraphService = Depends(get_service),
    access: AccessContext = Depends(get_access_context),
) -> dict:
    paths = service.get_neighborhood(entity_id, access=access, max_hops=min(max_hops, 3))
    return {"entity_id": entity_id, "paths": [p.model_dump() for p in paths]}
