"""API request and response Pydantic schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models import Citation, GraphPath, QueryTrace, RetrievedChunk


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=50)
    mode: Literal["auto", "vector", "graph", "hybrid", "hybrid_rerank"] = "auto"
    llm_provider: Literal["deterministic", "auto", "groq", "nvidia", "munito"] | None = None
    debug: bool = False
    roles: list[str] | None = None  # Optional override for non-prod role simulation


class QueryResponse(BaseModel):
    answer: str
    route: str
    confidence: float
    citations: list[Citation]
    trace_id: str
    refused: bool = False
    evidence: list[RetrievedChunk] | None = None
    graph_paths: list[GraphPath] | None = None
    trace: QueryTrace | None = None


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadyResponse(BaseModel):
    ready: bool
    details: dict[str, Any]
