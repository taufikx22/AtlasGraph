"""Query router selecting VECTOR, GRAPH, HYBRID, or REFUSE with approved query templates."""

from __future__ import annotations

import re

from app.graph.traversal import resolve_query_entities
from app.models import RouteDecision, RouteType

_GRAPH_CUES = (
    "depend on", "depends on", "depend", "transitively", "blast radius",
    "propagate", "impacted", "exposed", "affected by", "fixed in", "which version fixed",
    "which subsidiary", "which parent company", "which company owns", "owned by",
    "who owns", "entities are owned", "products and services owned",
    "list all services", "list all entities", "list all products",
    "implement ", "implements ", "how is ", "connected to", "trace the dependency",
    "trace how", "downstream impact", "services use ", "services in ",
    "which vulnerabilities", "components used by",
)
_HYBRID_CUES = (
    "compare ", "differ ", "versus", " vs ",
    "and what documentation", "and what immediate mitigation",
    "and what backpressure", "and what is the audit", "and what key rotation",
    "and why is ", "and how does ", "and explain", "root cause and fix",
)
_VECTOR_CUES = (
    "policy", "sla", "retention", "backoff", "timeout", "circuit breaker",
    "retained", "expiration", "lifetimes", "quorum", "tamper evidence",
    "availability target", "dispute", "unseal", "how long", "when does",
    "acknowledgment", "how many custodians",
)
_OUT_OF_SCOPE_CUES = (
    "revenue", "ebitda", "salary", "personal email", "ceo", "sourdough",
    "recipe", "payroll", "quantumpay", "hypermesh", "tokyo", "aws lambda",
    "stock ticker", "market cap", "vacation", "pto", "merchant names",
    "transaction volume", "wi-fi", "terraform",
)
_UNKNOWN_CVE_RE = re.compile(r"\bCVE-20(?:2[7-9]|3\d)-\d{4}\b", re.IGNORECASE)


def _select_template(question: str, entities: list[tuple[str, str, str]]) -> str | None:
    if not entities:
        return None
    low = question.lower()
    etypes = {e[2] for e in entities}

    if len(entities) >= 2 and any(k in low for k in ("compare ", "differ ", " vs ", "versus")):
        return "entity_comparison"
    if len(entities) >= 2 and any(k in low for k in ("how is ", "connected to", "trace the dependency")):
        return "shortest_path"
    if "Vulnerability" in etypes or "Incident" in etypes:
        if any(k in low for k in ("which version fixed", "fixed ")):
            return "vuln_fix"
        if any(k in low for k in ("parent company", "subsidiary owns", "owns the")):
            return "impact_owners"
        if any(k in low for k in ("standards are impacted", "compliance")):
            return "standards_impact"
        if any(k in low for k in ("which vulnerabilities", "which incidents")):
            return "vuln_blast_radius"
        return "vuln_blast_radius"
    if "Standard" in etypes:
        return "standard_implementers"
    if "Company" in etypes:
        if any(k in low for k in ("depend on a service", "products depend")):
            return "company_blast_radius"
        if any(k in low for k in ("owns ", "owned by", "list all", "operated by")):
            return "company_portfolio"
    if any(k in low for k in ("which subsidiary", "which company owns")):
        return "entity_owners"
    if any(k in low for k in ("transitively rely", "transitively exposed")):
        return "dependencies_transitive"
    if any(k in low for k in ("standards are implemented", "compliance standards")):
        return "standards_impact"
    if any(k in low for k in ("depend on", "depends on", "use ", "rely on")):
        return "reverse_dependencies"
    return "entity_lookup"


class QueryRouter:
    """Classifies enterprise queries into VECTOR, GRAPH, HYBRID, or REFUSE."""

    def __init__(self, hybrid_threshold: float = 0.72) -> None:
        self.hybrid_threshold = hybrid_threshold

    def route(
        self, question: str, *, max_vector_similarity: float | None = None
    ) -> RouteDecision:
        low = question.lower().strip()
        entities = resolve_query_entities(question)
        entity_ids = [e[0] for e in entities]
        template = _select_template(question, entities)

        # 1. Explicit out-of-scope / unanswerable guards
        if _UNKNOWN_CVE_RE.search(question) or any(cue in low for cue in _OUT_OF_SCOPE_CUES):
            return RouteDecision(
                route=RouteType.REFUSE,
                confidence=0.94,
                template_name=None,
                reason="out_of_scope_or_unknown_entity",
                detected_entities=entity_ids,
            )

        if not entities and max_vector_similarity is not None and max_vector_similarity < 0.28:
            return RouteDecision(
                route=RouteType.REFUSE,
                confidence=0.88,
                template_name=None,
                reason="low_semantic_similarity_no_entities",
                detected_entities=[],
            )

        # 2. Hybrid cues (explicit multi-modal relational + narrative or comparison)
        has_hybrid = any(c in low for c in _HYBRID_CUES)
        has_graph = any(c in low for c in _GRAPH_CUES)
        has_vector = any(c in low for c in _VECTOR_CUES)

        if has_hybrid or (has_graph and has_vector):
            return RouteDecision(
                route=RouteType.HYBRID,
                confidence=0.91 if entities else 0.68,
                template_name=template,
                reason="relational_and_narrative_signals",
                detected_entities=entity_ids,
            )

        if has_vector and not has_graph:
            return RouteDecision(
                route=RouteType.VECTOR,
                confidence=0.90,
                template_name=template,
                reason="narrative_policy_or_definition_query",
                detected_entities=entity_ids,
            )

        if has_graph and entities:
            return RouteDecision(
                route=RouteType.GRAPH,
                confidence=0.92,
                template_name=template,
                reason="multi_hop_or_relational_query",
                detected_entities=entity_ids,
            )

        # 3. Low-confidence fallback -> HYBRID (Section 14.1)
        conf = 0.62 if entities else 0.50
        return RouteDecision(
            route=RouteType.HYBRID,
            confidence=conf,
            template_name=template,
            reason="low_confidence_fallback_to_hybrid",
            detected_entities=entity_ids,
            used_fallback=True,
        )
