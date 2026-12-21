"""FastAPI dependency injection for service access, constant-time auth, and ACL context."""

from __future__ import annotations

import hmac

from fastapi import Depends, Header, HTTPException, Request, status

from app.models import AccessContext
from app.service import AtlasGraphService


def get_service(request: Request) -> AtlasGraphService:
    return request.app.state.service


def require_api_key(
    service: AtlasGraphService = Depends(get_service),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforce X-API-Key on public query/graph endpoints only when public_demo is disabled."""
    if service.settings.public_demo:
        return
    expected = service.settings.api_key
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def require_admin_api_key(
    service: AtlasGraphService = Depends(get_service),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Always protect /admin/* endpoints with constant-time X-API-Key validation.

    In production with no ATLASGRAPH_API_KEY configured, fail closed (403) so anonymous
    visitors cannot inspect admin diagnostics or trigger re-ingestion.
    """
    expected = service.settings.api_key
    if expected:
        if not hmac.compare_digest(x_api_key or "", expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )
        return
    if service.settings.env == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin endpoints require ATLASGRAPH_API_KEY to be configured in production.",
        )


def get_access_context(
    service: AtlasGraphService = Depends(get_service),
    x_user_id: str = Header(default="demo-user"),
    x_tenant_id: str | None = Header(default=None),
    x_roles: str = Header(default="engineer,analyst"),
) -> AccessContext:
    roles = [r.strip() for r in x_roles.split(",") if r.strip()]
    return AccessContext(
        user_id=x_user_id,
        tenant_id=x_tenant_id or service.settings.default_tenant,
        roles=roles or ["engineer"],
    )
