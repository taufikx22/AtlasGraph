"""Liveness, readiness (with backend dependency probes), and Prometheus metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app import __version__
from app.api.dependencies import get_service
from app.api.schemas import HealthResponse, ReadyResponse
from app.service import AtlasGraphService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready", response_model=ReadyResponse)
def ready(response: Response, service: AtlasGraphService = Depends(get_service)) -> ReadyResponse:
    deps = service.check_dependencies()
    is_ready = bool(service.ready and deps["graph_backend_ok"] and deps["vector_backend_ok"])
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    details = service.status() if service.ready else {"ready": False}
    details["dependencies"] = deps
    return ReadyResponse(ready=is_ready, details=details)


@router.get("/metrics")
def metrics(service: AtlasGraphService = Depends(get_service)) -> Response:
    body = service.metrics.render_prometheus()
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")
