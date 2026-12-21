"""Query-time entity resolution and readable provenance path serialization."""

from __future__ import annotations

from app.graph.extraction import find_entity_mentions
from app.graph.resolution import make_canonical_id
from app.models import GraphFact


def resolve_query_entities(question: str) -> list[tuple[str, str, str]]:
    """Return deduplicated list of (entity_id, canonical_name, entity_type) found in question."""
    mentions = find_entity_mentions(question, include_versions=True)
    seen: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for _s, _e, cname, etype in mentions:
        eid = make_canonical_id(etype, cname)
        if eid not in seen:
            seen.add(eid)
            out.append((eid, cname, etype))
    return out


def format_graph_fact(fact: GraphFact) -> str:
    """Format a GraphFact into a readable, provenance-bearing prompt statement."""
    return (
        f"GRAPH FACT (hop {fact.hop})\n"
        f"{fact.source_name} [{fact.source_type}] {fact.relationship_type} "
        f"{fact.target_name} [{fact.target_type}].\n"
        f"Source: {fact.document_id}:{fact.source_chunk_id}\n"
        f"Confidence: {fact.confidence:.2f}"
    )
