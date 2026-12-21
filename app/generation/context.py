"""Hybrid context builder formatting provenance-bearing graph facts and text evidence."""

from __future__ import annotations

from app.graph.traversal import format_graph_fact
from app.models import GraphFact, RetrievedChunk


def build_grounded_context(
    graph_facts: list[GraphFact],
    chunks: list[RetrievedChunk],
    *,
    max_chars: int = 12000,
    max_facts: int = 24,
) -> tuple[str, int]:
    """Assemble budgeted, deduplicated context distinguishing GRAPH FACT vs TEXT EVIDENCE.

    Returns (formatted_context_text, included_item_count).
    """
    blocks: list[str] = []
    used_chars = 0
    included = 0

    # Deduplicate graph facts and prioritize closer hops + higher confidence
    seen_facts: set[tuple[str, str, str]] = set()
    ordered_facts = sorted(graph_facts, key=lambda f: (f.hop, -f.confidence))
    for fact in ordered_facts:
        key = (fact.source_id, fact.relationship_type, fact.target_id)
        if key in seen_facts:
            continue
        seen_facts.add(key)
        block = format_graph_fact(fact)
        if used_chars + len(block) + 2 > max_chars:
            break
        blocks.append(block)
        used_chars += len(block) + 2
        included += 1
        if included >= max_facts:
            break

    # Add text evidence chunks with explicit source chunk IDs
    seen_chunks: set[str] = set()
    for ch in chunks:
        if ch.chunk_id in seen_chunks:
            continue
        seen_chunks.add(ch.chunk_id)
        excerpt = ch.text.strip()
        block = (
            f"TEXT EVIDENCE ({ch.source})\n"
            f"Section: {ch.section_path}\n"
            f"{excerpt}\n"
            f"Source: {ch.document_id}:{ch.chunk_id}\n"
            f"Score: {ch.score:.3f}"
        )
        if used_chars + len(block) + 2 > max_chars:
            remaining = max_chars - used_chars - 120
            if remaining > 150:
                clipped = (
                    f"TEXT EVIDENCE ({ch.source})\n"
                    f"Section: {ch.section_path}\n"
                    f"{excerpt[:remaining]}...\n"
                    f"Source: {ch.document_id}:{ch.chunk_id}"
                )
                blocks.append(clipped)
                included += 1
            break
        blocks.append(block)
        used_chars += len(block) + 2
        included += 1

    return "\n\n---\n\n".join(blocks), included
