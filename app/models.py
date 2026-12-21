"""Core domain models shared across ingestion, graph, retrieval, generation, and eval."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EntityType(str, Enum):
    COMPANY = "Company"
    PRODUCT = "Product"
    SERVICE = "Service"
    COMPONENT = "Component"
    TECHNOLOGY = "Technology"
    VERSION = "Version"
    INCIDENT = "Incident"
    VULNERABILITY = "Vulnerability"
    STANDARD = "Standard"
    DOCUMENT = "Document"


class RelationshipType(str, Enum):
    OWNS = "OWNS"
    DEPENDS_ON = "DEPENDS_ON"
    USES = "USES"
    PART_OF = "PART_OF"
    AFFECTED_BY = "AFFECTED_BY"
    FIXED_IN = "FIXED_IN"
    IMPLEMENTS = "IMPLEMENTS"
    COMPATIBLE_WITH = "COMPATIBLE_WITH"
    RELEASED_AS = "RELEASED_AS"
    MENTIONED_IN = "MENTIONED_IN"


class RouteType(str, Enum):
    VECTOR = "VECTOR"
    GRAPH = "GRAPH"
    HYBRID = "HYBRID"
    REFUSE = "REFUSE"


class AccessContext(BaseModel):
    """Caller authorization context enforced pre-retrieval across vector and graph layers."""

    user_id: str = "anonymous"
    tenant_id: str = "meridian"
    roles: list[str] = Field(default_factory=lambda: ["engineer", "analyst"])

    def can_access(self, tenant_id: str, visibility: str, allowed_roles: list[str]) -> bool:
        if visibility == "public":
            return True
        if tenant_id != self.tenant_id:
            return False
        if not allowed_roles:
            return True
        return bool(set(self.roles).intersection(allowed_roles))


class Document(BaseModel):
    id: str
    source_uri: str
    title: str
    document_type: str = "general"
    published_at: str = ""
    retrieved_at: str = Field(default_factory=utc_now_iso)
    content_hash: str
    version: str = "1.0"
    visibility: str = "internal"
    tenant_id: str = "meridian"
    allowed_roles: list[str] = Field(default_factory=lambda: ["engineer", "analyst", "security_admin"])
    body: str = ""


class Chunk(BaseModel):
    id: str
    document_id: str
    ordinal: int
    section_ordinal: int = 0
    section_path: str
    text: str
    token_count: int
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Entity(BaseModel):
    id: str
    entity_type: EntityType
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    first_seen: str = Field(default_factory=utc_now_iso)
    last_seen: str = Field(default_factory=utc_now_iso)
    properties: dict[str, Any] = Field(default_factory=dict)


class Relationship(BaseModel):
    source_entity_id: str
    target_entity_id: str
    relationship_type: RelationshipType
    confidence: float = 1.0
    source_chunk_id: str
    document_id: str
    extraction_model: str = "deterministic-extractor-v1"
    created_at: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorRecord(BaseModel):
    chunk_id: str
    document_id: str
    section_path: str
    text: str
    entity_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    section_path: str
    text: str
    score: float
    source: str = "vector"  # vector | graph | hybrid
    entity_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphFact(BaseModel):
    source_id: str
    source_name: str
    source_type: str
    relationship_type: str
    target_id: str
    target_name: str
    target_type: str
    source_chunk_id: str
    document_id: str
    confidence: float = 1.0
    hop: int = 1


class GraphPath(BaseModel):
    template_name: str
    nodes: list[dict[str, str]]
    edges: list[GraphFact]
    score: float = 1.0


class RouteDecision(BaseModel):
    route: RouteType
    confidence: float
    template_name: str | None = None
    reason: str = ""
    detected_entities: list[str] = Field(default_factory=list)
    used_fallback: bool = False


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    section_path: str = ""
    excerpt: str = ""


class CitationValidationResult(BaseModel):
    valid: bool
    checked_count: int = 0
    valid_count: int = 0
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_claims: int = 0
    action_taken: str = "accepted"  # accepted | stripped_invalid | refused


class QueryTrace(BaseModel):
    trace_id: str
    request_id: str
    user_id: str
    tenant_id: str
    question: str
    route: str
    route_confidence: float
    vector_candidates: int = 0
    vector_latency_ms: float = 0.0
    graph_entities: list[str] = Field(default_factory=list)
    graph_query_template: str | None = None
    graph_latency_ms: float = 0.0
    graph_path_count: int = 0
    router_latency_ms: float = 0.0
    reranker_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    llm_model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    citation_validation: CitationValidationResult | None = None
    final_status: str = "ok"
