"""Graph retrieval executing approved parameterized templates with shared chunk provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.graph.repository import GraphRepository
from app.graph.traversal import resolve_query_entities
from app.ingestion.provenance import ProvenanceRegistry
from app.models import AccessContext, GraphFact, GraphPath, RetrievedChunk


@dataclass
class GraphRetrievalResult:
    paths: list[GraphPath]
    facts: list[GraphFact]
    chunks: list[RetrievedChunk]
    entities: list[str]
    template_name: str


class GraphRetriever:
    """Resolves entities in a question, runs an approved template, and retrieves provenance chunks."""

    def __init__(self, repo: GraphRepository, provenance: ProvenanceRegistry) -> None:
        self.repo = repo
        self.provenance = provenance

    def _choose_fallback_template(self, question: str, entities: list[tuple[str, str, str]]) -> str:
        low = question.lower()
        etypes = {e[2] for e in entities}
        if len(entities) >= 2 and any(k in low for k in ("compare", "differ", "versus", "vs")):
            return "entity_comparison"
        if len(entities) >= 2 and any(k in low for k in ("path", "connected", "trace", "propagate", "how is")):
            return "shortest_path"
        if "Vulnerability" in etypes or "Incident" in etypes:
            if any(k in low for k in ("fixed", "patch", "version")):
                return "vuln_fix"
            if any(k in low for k in ("owner", "own", "subsidiary", "parent company")):
                return "impact_owners"
            return "vuln_blast_radius"
        if "Standard" in etypes:
            return "standard_implementers"
        if "Company" in etypes:
            if any(k in low for k in ("depend", "impact", "blast", "use")):
                return "company_blast_radius"
            return "company_portfolio"
        if any(k in low for k in ("owns", "owner", "owned by", "subsidiary")):
            return "entity_owners"
        if any(k in low for k in ("standard", "compliance", "pci", "soc 2", "fips", "iso")):
            return "standards_impact"
        if any(k in low for k in ("vulnerabilit", "cve", "incident", "affected", "exposed")):
            return "entity_vulnerabilities"
        if any(k in low for k in ("depend on", "use ", "rely on")) and not any(k in low for k in ("does", "downstream", "transitively rely")):
            return "reverse_dependencies"
        return "entity_lookup"

    def retrieve(
        self,
        question: str,
        *,
        access: AccessContext,
        template_name: str | None = None,
        entity_ids: list[str] | None = None,
        max_hops: int = 3,
        limit: int = 60,
        top_k_chunks: int = 8,
    ) -> GraphRetrievalResult:
        resolved = resolve_query_entities(question)
        chosen_ids = entity_ids if entity_ids is not None else [r[0] for r in resolved]
        chosen_template = template_name or self._choose_fallback_template(question, resolved)

        if not chosen_ids:
            return GraphRetrievalResult(paths=[], facts=[], chunks=[], entities=[], template_name=chosen_template)

        # Anchor selection: for vulnerability/incident blast radius, start from vuln/incident entity
        ordered_ids = list(chosen_ids)
        index_map = {eid: idx for idx, eid in enumerate(ordered_ids)}
        if chosen_template in {"vuln_fix", "vuln_blast_radius", "impact_owners"}:
            ordered_ids.sort(key=lambda eid: (0 if eid.startswith(("vuln:", "incident:")) else 1, index_map[eid]))
        elif chosen_template == "standard_implementers":
            ordered_ids.sort(key=lambda eid: (0 if eid.startswith("standard:") else 1, index_map[eid]))
        elif chosen_template in {"company_portfolio", "company_blast_radius"}:
            ordered_ids.sort(key=lambda eid: (0 if eid.startswith("company:") else 1, index_map[eid]))

        params: dict[str, Any] = {
            "entity_id": ordered_ids[0],
            "target_entity_id": ordered_ids[1] if len(ordered_ids) >= 2 else "",
            "max_hops": max_hops,
            "limit": limit,
        }

        paths = self.repo.run_template(
            chosen_template, params=params, access=access, documents=self.provenance.documents
        )

        # If a specialized 2-entity template yielded nothing, broaden to entity_lookup for each
        if not paths and len(ordered_ids) >= 2 and chosen_template == "shortest_path":
            for eid in ordered_ids[:2]:
                paths.extend(
                    self.repo.run_template(
                        "vuln_blast_radius" if eid.startswith(("vuln:", "incident:")) else "dependencies_transitive",
                        params={"entity_id": eid, "max_hops": max_hops, "limit": limit},
                        access=access,
                        documents=self.provenance.documents,
                    )
                )

        # Collect unique provenance facts sorted by hop and confidence
        seen_facts: set[tuple[str, str, str, str]] = set()
        facts: list[GraphFact] = []
        chunk_scores: dict[str, float] = {}
        for p in paths:
            for f in p.edges:
                fkey = (f.source_id, f.target_id, f.relationship_type, f.source_chunk_id)
                if fkey not in seen_facts:
                    seen_facts.add(fkey)
                    facts.append(f)
                # Score provenance chunks higher when supported by multiple facts & closer hops
                boost = (1.0 / (1.0 + 0.35 * (f.hop - 1))) * f.confidence
                chunk_scores[f.source_chunk_id] = chunk_scores.get(f.source_chunk_id, 0.0) + boost

        facts.sort(key=lambda x: (x.hop, -x.confidence))

        # Resolve provenance chunks back to authoritative text (respecting ACL!)
        ranked_cids = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)
        chunks: list[RetrievedChunk] = []
        max_sc = ranked_cids[0][1] if ranked_cids else 1.0
        for cid, sc in ranked_cids:
            ch, doc = self.provenance.resolve_chunk(cid)
            if not ch or not doc:
                continue
            if not access.can_access(doc.tenant_id, doc.visibility, doc.allowed_roles):
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=ch.id,
                    document_id=doc.id,
                    section_path=ch.section_path,
                    text=ch.text,
                    score=round(sc / max(max_sc, 1e-6), 5),
                    source="graph",
                    metadata=ch.metadata,
                )
            )
            if len(chunks) >= top_k_chunks:
                break

        return GraphRetrievalResult(
            paths=paths,
            facts=facts,
            chunks=chunks,
            entities=ordered_ids,
            template_name=chosen_template,
        )
