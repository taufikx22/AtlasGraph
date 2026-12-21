"""FastAPI application entrypoint serving the API and Editorial Light Bento diagnostic workbench."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse

from app import __version__
from app.api.routes import admin, health, meta, query
from app.config.logging import configure_logging
from app.config.settings import get_settings
from app.service import AtlasGraphService

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
DESIGN_DIR = ROOT_DIR / "docs" / "design"
logger = logging.getLogger("atlasgraph.startup")


def create_app(service: AtlasGraphService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        configure_logging(settings.log_level)
        if settings.env == "production":
            if settings.public_demo:
                logger.info(
                    "Running in public portfolio demo mode (ATLASGRAPH_PUBLIC_DEMO=true). "
                    "Public routes /, /query, /graph, /health, /ready, /metrics are open; /admin/* stays protected."
                )
            elif not settings.api_key:
                logger.warning(
                    "ATLASGRAPH_API_KEY is empty with ATLASGRAPH_PUBLIC_DEMO=false in production mode; "
                    "set ATLASGRAPH_API_KEY or front with an authenticated proxy."
                )

        if not hasattr(app.state, "service") or app.state.service is None:
            svc = AtlasGraphService(settings)
            if settings.backend == "local" and svc.load_local_indexes():
                logger.info("Loaded pre-baked local index artifacts from disk.")
            else:
                svc.build_indexes(persist=(settings.backend == "local"))
            app.state.service = svc
        elif not app.state.service.ready:
            app.state.service.build_indexes(persist=False)
        try:
            yield
        finally:
            svc_ref: AtlasGraphService | None = getattr(app.state, "service", None)
            if svc_ref is not None:
                svc_ref.close()

    app = FastAPI(
        title="AtlasGraph API",
        version=__version__,
        description="Production-oriented Hybrid Knowledge Graph + Vector RAG with shared chunk provenance, query routing, and citation validation.",
        lifespan=lifespan,
    )
    if service is not None:
        app.state.service = service

    @app.middleware("http")
    async def security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    app.include_router(health.router)
    app.include_router(meta.router)
    app.include_router(query.router)
    app.include_router(admin.router)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def ui() -> str:
        return UI_PATH.read_text(encoding="utf-8")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        path = DESIGN_DIR / "favicon.svg"
        if not path.exists():
            raise HTTPException(status_code=404, detail="favicon.svg not found")
        return FileResponse(path, media_type="image/svg+xml")

    @app.get("/static/ui-tokens.css", include_in_schema=False)
    def ui_tokens_css() -> FileResponse:
        path = DESIGN_DIR / "ui-tokens.css"
        if not path.exists():
            raise HTTPException(status_code=404, detail="ui-tokens.css not found")
        return FileResponse(path, media_type="text/css")

    @app.get("/static/atlasgraph-logo.svg", include_in_schema=False)
    def logo_svg() -> FileResponse:
        path = DESIGN_DIR / "atlasgraph-logo.svg"
        if not path.exists():
            raise HTTPException(status_code=404, detail="atlasgraph-logo.svg not found")
        return FileResponse(path, media_type="image/svg+xml")

    return app


app = create_app()
