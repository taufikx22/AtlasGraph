"""Structured entity and relationship extraction validated against the bounded ontology."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from app.graph.resolution import CANONICAL_ENTITY_CATALOG, EntityResolver, make_canonical_id, normalize_name
from app.graph.schema import OntologySchema
from app.llm.providers import LLMProvider
from app.models import Chunk, Document, Entity, EntityType, Relationship, RelationshipType


class ExtractedEntity(BaseModel):
    type: str
    name: str
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class ExtractedRelationship(BaseModel):
    source: str
    source_type: str
    type: str
    target: str
    target_type: str
    confidence: float = Field(default=0.92, ge=0.0, le=1.0)


class ExtractionPayload(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)


@dataclass
class ExtractionStats:
    chunks_processed: int = 0
    entities_extracted: int = 0
    relationships_extracted: int = 0
    rejected_invalid: int = 0
    quarantined_chunks: list[str] = field(default_factory=list)


# Explicit declarative sentence patterns matching real engineering doc phrasing
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:is not|not affected|unaffected|does not|do not|distinct from|separate from|must not be confused|never)\b",
    re.IGNORECASE,
)


def _build_mention_patterns() -> list[tuple[re.Pattern[str], str, str]]:
    """Build length-sorted regex patterns for every known entity & alias (longest match wins)."""
    entries: list[tuple[str, str, str]] = []
    for item in CANONICAL_ENTITY_CATALOG:
        etype = item["type"]
        cname = item["name"]
        for form in [cname, *item.get("aliases", [])]:
            if len(form) >= 2:
                entries.append((form, cname, etype))
    # Sort longest-first so "Meridian Payments EU" beats "Meridian"
    entries.sort(key=lambda x: len(x[0]), reverse=True)
    patterns: list[tuple[re.Pattern[str], str, str]] = []
    for form, cname, etype in entries:
        esc = re.escape(form)
        pat = re.compile(rf"(?<![A-Za-z0-9_-]){esc}(?![A-Za-z0-9_-])", re.IGNORECASE)
        patterns.append((pat, cname, etype))
    return patterns


_MENTION_PATTERNS = _build_mention_patterns()


def find_entity_mentions(text: str, *, include_versions: bool = True) -> list[tuple[int, int, str, str]]:
    """Find non-overlapping (start, end, canonical_name, entity_type) mentions in text."""
    hits: list[tuple[int, int, str, str]] = []
    occupied: list[tuple[int, int]] = []
    for pat, cname, etype in _MENTION_PATTERNS:
        if not include_versions and etype == "Version":
            continue
        for m in pat.finditer(text):
            s, e = m.span()
            if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
                continue
            occupied.append((s, e))
            hits.append((s, e, cname, etype))
    hits.sort(key=lambda x: x[0])
    return hits


def find_raw_mentions(text: str) -> list[tuple[int, int, str, str]]:
    """Find surface-form mentions (preserving un-canonicalized text for resolution/ablation)."""
    hits: list[tuple[int, int, str, str]] = []
    occupied: list[tuple[int, int]] = []
    for pat, _cname, etype in _MENTION_PATTERNS:
        for m in pat.finditer(text):
            s, e = m.span()
            if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
                continue
            occupied.append((s, e))
            hits.append((s, e, m.group(0), etype))
    hits.sort(key=lambda x: x[0])
    return hits


def _extract_from_sentence(sentence: str) -> list[ExtractedRelationship]:
    """Extract typed relationships from a single engineering documentation sentence."""
    if not sentence.strip() or _CLAUSE_NEGATION_RE.search(sentence):
        return []

    rels: list[ExtractedRelationship] = []
    mentions = find_raw_mentions(sentence)
    if len(mentions) < 2:
        return rels

    low = sentence.lower()

    def add(src_m: tuple[int, int, str, str], rtype: str, tgt_m: tuple[int, int, str, str], conf: float = 0.93) -> None:
        rels.append(
            ExtractedRelationship(
                source=src_m[2],
                source_type=src_m[3],
                type=rtype,
                target=tgt_m[2],
                target_type=tgt_m[3],
                confidence=conf,
            )
        )

    def _split_by_cue(cue: str) -> tuple[list[tuple[int, int, str, str]], list[tuple[int, int, str, str]]]:
        idx = low.find(cue)
        if idx == -1:
            return [], []
        before = [m for m in mentions if m[1] <= idx + 1]
        after = [m for m in mentions if m[0] >= idx + len(cue) - 1]
        return before, after

    # 1. OWNS
    for cue in (" owns and operates ", " owns ", " operated by ", " owned by "):
        before, after = _split_by_cue(cue)
        if not before or not after:
            continue
        if cue in (" operated by ", " owned by "):
            for tgt in after:
                if tgt[3] == "Company":
                    for src in before:
                        if src[3] in {"Product", "Service", "Component"}:
                            add(tgt, "OWNS", src)
        else:
            for src in before:
                if src[3] == "Company":
                    for tgt in after:
                        if tgt[3] in {"Company", "Product", "Service", "Component"}:
                            add(src, "OWNS", tgt)

    # 2. PART_OF / subsidiary
    for cue in (" is part of ", " is a wholly owned subsidiary of ", " is a subsidiary of ", " subsidiary of "):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before[:2]:
                if src[3] in {"Service", "Component", "Company"}:
                    for tgt in after[:1]:
                        if tgt[3] in {"Product", "Service", "Company"}:
                            add(src, "PART_OF", tgt)
                            if tgt[3] == "Company" and src[3] == "Company":
                                add(tgt, "OWNS", src)

    # 3. DEPENDS_ON
    for cue in (" depends on ", " depend on ", " transitively rely on "):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before:
                if src[3] in {"Product", "Service", "Component"}:
                    for tgt in after:
                        if tgt[3] in {"Service", "Component", "Technology"} and src[2].lower() != tgt[2].lower():
                            add(src, "DEPENDS_ON", tgt, conf=0.94)

    # 4. USES / is used by
    for cue in (" uses ", " use ", " is used by ", " used by "):
        before, after = _split_by_cue(cue)
        if not before or not after:
            continue
        if "used by" in cue:
            for tgt in after:
                if tgt[3] in {"Product", "Service", "Component"}:
                    for src in before:
                        if src[3] in {"Component", "Technology"}:
                            # If component used by service, also record runtime dependency for crypto/auth libs
                            add(tgt, "USES", src, conf=0.92)
                            if src[3] == "Component":
                                add(tgt, "DEPENDS_ON", src, conf=0.88)
        else:
            for src in before:
                if src[3] in {"Product", "Service", "Component"}:
                    for tgt in after:
                        if tgt[3] in {"Component", "Technology"}:
                            add(src, "USES", tgt, conf=0.92)

    # 5. AFFECTED_BY
    for cue in (" affected by ", " was affected by ", " were affected by ", " directly affected by "):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before:
                if src[3] in {"Product", "Service", "Component", "Version"}:
                    for tgt in after:
                        if tgt[3] in {"Vulnerability", "Incident"}:
                            add(src, "AFFECTED_BY", tgt, conf=0.96)

    # 6. FIXED_IN
    for cue in (" fixed in ", " was fixed in "):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before:
                if src[3] in {"Vulnerability", "Incident"}:
                    for tgt in after[:1]:
                        if tgt[3] == "Version":
                            add(src, "FIXED_IN", tgt, conf=0.97)

    # 7. IMPLEMENTS
    for cue in (" implements ", " implement "):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before:
                if src[3] in {"Product", "Service", "Component"}:
                    for tgt in after:
                        if tgt[3] == "Standard":
                            add(src, "IMPLEMENTS", tgt, conf=0.95)

    # 8. RELEASED_AS
    for cue in (" released as ",):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before[:1]:
                if src[3] in {"Product", "Service", "Component"}:
                    for tgt in after[:1]:
                        if tgt[3] == "Version":
                            add(src, "RELEASED_AS", tgt, conf=0.96)

    # 9. COMPATIBLE_WITH
    for cue in (" compatible with ",):
        before, after = _split_by_cue(cue)
        if before and after:
            for src in before[:1]:
                if src[3] in {"Product", "Service", "Component", "Version"}:
                    for tgt in after:
                        if tgt[3] in {"Product", "Service", "Technology", "Version"}:
                            add(src, "COMPATIBLE_WITH", tgt, conf=0.90)

    # 10. Markdown release matrix row handling: | Entity | Version | Owner | Standard |
    if sentence.strip().startswith("|") and sentence.strip().endswith("|"):
        cells = [c.strip() for c in sentence.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0] not in {"Entity", "---"} and not cells[0].startswith("---"):
            ent_m = find_raw_mentions(cells[0])
            ver_m = find_raw_mentions(cells[1])
            own_m = find_raw_mentions(cells[2])
            std_m = find_raw_mentions(cells[3])
            if ent_m:
                e = ent_m[0]
                if ver_m and ver_m[0][3] == "Version":
                    add(e, "RELEASED_AS", ver_m[0], conf=0.98)
                if own_m and own_m[0][3] == "Company":
                    add(own_m[0], "OWNS", e, conf=0.98)
                if std_m and std_m[0][3] == "Standard":
                    add(e, "IMPLEMENTS", std_m[0], conf=0.98)

    return rels


def extract_chunk_deterministic(chunk: Chunk) -> ExtractionPayload:
    """Fast, reproducible structured extractor adhering to ExtractionPayload schema."""
    entities: list[ExtractedEntity] = []
    relationships: list[ExtractedRelationship] = []
    seen_ent: set[tuple[str, str]] = set()

    for _s, _e, surface, etype in find_raw_mentions(chunk.text):
        key = (etype, surface.lower())
        if key not in seen_ent:
            seen_ent.add(key)
            entities.append(ExtractedEntity(type=etype, name=surface, confidence=0.95))

    # Handle multi-sentence lines + markdown table rows cleanly
    lines = chunk.text.split("\n")
    for line in lines:
        sline = line.strip()
        if not sline:
            continue
        if sline.startswith("|"):
            relationships.extend(_extract_from_sentence(sline))
        else:
            # Handle bullets stripping leading "- "
            clean_line = re.sub(r"^[-*]\s+", "", sline)
            for sent in _SENTENCE_SPLIT_RE.split(clean_line):
                relationships.extend(_extract_from_sentence(sent))

    return ExtractionPayload(entities=entities, relationships=relationships)


def extract_chunk_with_llm(
    chunk: Chunk, llm: LLMProvider, ontology: OntologySchema
) -> ExtractionPayload:
    """Optional live LLM structured extractor with strict Pydantic & ontology validation."""
    system_prompt = (
        "You are an information extraction engine. Return ONLY valid JSON matching:\n"
        '{"entities":[{"type":"...","name":"...","confidence":0.95}],'
        '"relationships":[{"source":"...","source_type":"...","type":"...","target":"...","target_type":"...","confidence":0.9}]}\n'
        f"Allowed entity types: {sorted(ontology.entity_types)}\n"
        f"Allowed relationship types: {sorted(ontology.relationship_rules.keys())}\n"
        "Never invent facts not explicitly stated in the text. Do not output markdown fences."
    )
    user_prompt = f"Section: {chunk.section_path}\nText:\n{chunk.text}"
    resp = llm.generate(system_prompt, user_prompt, max_tokens=900)
    raw = resp.text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    data = json.loads(raw)
    return ExtractionPayload.model_validate(data)


def run_graph_extraction(
    documents: list[Document],
    chunks: list[Chunk],
    ontology: OntologySchema,
    resolver: EntityResolver,
    *,
    llm: LLMProvider | None = None,
) -> tuple[list[Entity], list[Relationship], dict[str, list[str]], ExtractionStats]:
    """Extract, validate, resolve, and link all entities/relationships with chunk provenance.

    Returns:
        entities: Deduplicated canonical Entity list
        relationships: Validated Relationship list carrying source_chunk_id
        chunk_entity_map: Maps chunk_id -> list of canonical entity_ids mentioned in chunk
        stats: Extraction metrics & quarantined chunk IDs
    """
    entities_by_id: dict[str, Entity] = {}
    relationships: list[Relationship] = []
    seen_rels: set[tuple[str, str, str, str]] = set()
    chunk_entity_map: dict[str, list[str]] = {}
    stats = ExtractionStats()

    # Register Document provenance nodes
    for doc in documents:
        doc_node_id = make_canonical_id("Document", doc.id)
        entities_by_id[doc_node_id] = Entity(
            id=doc_node_id,
            entity_type=EntityType.DOCUMENT,
            canonical_name=doc.id,
            aliases=[doc.title],
            confidence=1.0,
            properties={
                "title": doc.title,
                "document_type": doc.document_type,
                "visibility": doc.visibility,
                "tenant_id": doc.tenant_id,
                "allowed_roles": doc.allowed_roles,
            },
        )

    for chunk in chunks:
        stats.chunks_processed += 1
        extraction_model = "deterministic-extractor-v1"
        try:
            if llm is not None:
                payload = extract_chunk_with_llm(chunk, llm, ontology)
                extraction_model = llm.model_name
            else:
                payload = extract_chunk_deterministic(chunk)
        except Exception:
            # Quarantine malformed output rather than silently corrupting the graph
            stats.quarantined_chunks.append(chunk.id)
            payload = extract_chunk_deterministic(chunk)

        doc_node_id = make_canonical_id("Document", chunk.document_id)
        chunk_eids: set[str] = set()

        for ent in payload.entities:
            if not ontology.validate_entity_type(ent.type):
                stats.rejected_invalid += 1
                continue
            cid, cname, conf, _method = resolver.resolve(ent.name, ent.type)
            chunk_eids.add(cid)
            if cid not in entities_by_id:
                entities_by_id[cid] = Entity(
                    id=cid,
                    entity_type=EntityType(ent.type),
                    canonical_name=cname,
                    aliases=resolver.get_aliases(cid),
                    confidence=round(min(ent.confidence, conf), 3),
                )
            else:
                existing = entities_by_id[cid]
                if not resolver.disable_resolution:
                    merged_aliases = set(existing.aliases) | set(resolver.get_aliases(cid))
                    if normalize_name(ent.name) != normalize_name(existing.canonical_name):
                        merged_aliases.add(ent.name.strip())
                    existing.aliases = sorted(merged_aliases)

            # Provenance anchor: MENTIONED_IN Document
            prov_key = (cid, doc_node_id, "MENTIONED_IN", chunk.id)
            if prov_key not in seen_rels:
                seen_rels.add(prov_key)
                relationships.append(
                    Relationship(
                        source_entity_id=cid,
                        target_entity_id=doc_node_id,
                        relationship_type=RelationshipType.MENTIONED_IN,
                        confidence=1.0,
                        source_chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        extraction_model=extraction_model,
                    )
                )
            stats.entities_extracted += 1

        for rel in payload.relationships:
            ok, _reason = ontology.validate_relationship(rel.type, rel.source_type, rel.target_type)
            if not ok:
                stats.rejected_invalid += 1
                continue
            src_id, src_name, src_conf, _ = resolver.resolve(rel.source, rel.source_type)
            tgt_id, tgt_name, tgt_conf, _ = resolver.resolve(rel.target, rel.target_type)
            if src_id == tgt_id:
                continue

            for eid, cname, etype, conf in (
                (src_id, src_name, rel.source_type, src_conf),
                (tgt_id, tgt_name, rel.target_type, tgt_conf),
            ):
                if eid not in entities_by_id:
                    entities_by_id[eid] = Entity(
                        id=eid,
                        entity_type=EntityType(etype),
                        canonical_name=cname,
                        aliases=resolver.get_aliases(eid),
                        confidence=round(conf, 3),
                    )
                chunk_eids.add(eid)

            rkey = (src_id, tgt_id, rel.type, chunk.id)
            if rkey not in seen_rels:
                seen_rels.add(rkey)
                relationships.append(
                    Relationship(
                        source_entity_id=src_id,
                        target_entity_id=tgt_id,
                        relationship_type=RelationshipType(rel.type),
                        confidence=round(min(rel.confidence, src_conf, tgt_conf), 3),
                        source_chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        extraction_model=extraction_model,
                    )
                )
                stats.relationships_extracted += 1

        chunk_entity_map[chunk.id] = sorted(chunk_eids)

    return list(entities_by_id.values()), relationships, chunk_entity_map, stats
