"""Graph repository protocol with both Local (JSON/in-memory) and Neo4j 5+ backends."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Protocol

import yaml

from app.graph.constraints import NEO4J_CONSTRAINT_STATEMENTS
from app.models import AccessContext, Document, Entity, GraphFact, GraphPath, Relationship


class GraphRepository(Protocol):
    templates: dict[str, dict[str, Any]]

    def clear(self) -> None: ...
    def upsert_graph(self, entities: list[Entity], relationships: list[Relationship]) -> None: ...
    def run_template(
        self,
        template_name: str,
        params: dict[str, Any],
        access: AccessContext,
        documents: dict[str, Document],
    ) -> list[GraphPath]: ...
    def stats(self) -> dict[str, Any]: ...
    def ping(self) -> bool: ...
    def close(self) -> None: ...


def load_cypher_templates(path: Path) -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return dict(raw.get("templates") or {})


class LocalGraphRepository:
    """Offline-ready property graph implementing MERGE semantics and approved query templates."""

    def __init__(self, templates_path: Path, persist_path: Path | None = None) -> None:
        self.templates = load_cypher_templates(templates_path)
        self.persist_path = persist_path
        self.entities: dict[str, Entity] = {}
        self.relationships: list[Relationship] = []
        self._out: dict[str, list[Relationship]] = {}
        self._in: dict[str, list[Relationship]] = {}
        self._rel_keys: set[tuple[str, str, str, str]] = set()

    def clear(self) -> None:
        self.entities.clear()
        self.relationships.clear()
        self._out.clear()
        self._in.clear()
        self._rel_keys.clear()

    def upsert_graph(self, entities: list[Entity], relationships: list[Relationship]) -> None:
        # MERGE semantics: upsert nodes by deterministic canonical id
        for ent in entities:
            if ent.id in self.entities:
                existing = self.entities[ent.id]
                merged_aliases = sorted(set(existing.aliases) | set(ent.aliases))
                existing.aliases = merged_aliases
                existing.confidence = max(existing.confidence, ent.confidence)
                existing.properties.update(ent.properties)
            else:
                self.entities[ent.id] = ent

        # MERGE semantics for relationships keyed by (src, tgt, type, source_chunk_id)
        for rel in relationships:
            key = (rel.source_entity_id, rel.target_entity_id, rel.relationship_type.value, rel.source_chunk_id)
            if key in self._rel_keys:
                continue
            self._rel_keys.add(key)
            self.relationships.append(rel)
            self._out.setdefault(rel.source_entity_id, []).append(rel)
            self._in.setdefault(rel.target_entity_id, []).append(rel)

    def inject_edge(self, rel: Relationship) -> None:
        """Used for Deliberate Failure Exercise #5 (false relationship injection)."""
        self.upsert_graph([], [rel])

    def save(self, path: Path | None = None) -> None:
        target = path or self.persist_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entities": [e.model_dump() for e in self.entities.values()],
            "relationships": [r.model_dump() for r in self.relationships],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path | None = None) -> bool:
        target = path or self.persist_path
        if target is None or not target.exists():
            return False
        data = json.loads(target.read_text(encoding="utf-8"))
        self.clear()
        entities = [Entity.model_validate(e) for e in data.get("entities", [])]
        rels = [Relationship.model_validate(r) for r in data.get("relationships", [])]
        self.upsert_graph(entities, rels)
        return True

    def _allowed(self, rel: Relationship, access: AccessContext, documents: dict[str, Document]) -> bool:
        doc = documents.get(rel.document_id)
        if not doc:
            return False
        return access.can_access(doc.tenant_id, doc.visibility, doc.allowed_roles)

    def _to_fact(self, rel: Relationship, hop: int = 1) -> GraphFact:
        s = self.entities.get(rel.source_entity_id)
        t = self.entities.get(rel.target_entity_id)
        return GraphFact(
            source_id=rel.source_entity_id,
            source_name=s.canonical_name if s else rel.source_entity_id,
            source_type=s.entity_type.value if s else "Entity",
            relationship_type=rel.relationship_type.value,
            target_id=rel.target_entity_id,
            target_name=t.canonical_name if t else rel.target_entity_id,
            target_type=t.entity_type.value if t else "Entity",
            source_chunk_id=rel.source_chunk_id,
            document_id=rel.document_id,
            confidence=rel.confidence,
            hop=hop,
        )

    def _make_path(self, template_name: str, edges: list[GraphFact], score: float = 1.0) -> GraphPath:
        seen: dict[str, dict[str, str]] = {}
        for f in edges:
            seen.setdefault(f.source_id, {"id": f.source_id, "name": f.source_name, "type": f.source_type})
            seen.setdefault(f.target_id, {"id": f.target_id, "name": f.target_name, "type": f.target_type})
        return GraphPath(template_name=template_name, nodes=list(seen.values()), edges=edges, score=score)

    def _bfs(
        self,
        start_id: str,
        *,
        direction: str,  # out | in | both
        rel_types: set[str] | None,
        max_hops: int,
        limit: int,
        access: AccessContext,
        documents: dict[str, Document],
    ) -> list[GraphFact]:
        if start_id not in self.entities:
            return []
        visited_edges: set[tuple[str, str, str, str]] = set()
        facts: list[GraphFact] = []
        queue: deque[tuple[str, int]] = deque([(start_id, 0)])
        seen_depth: dict[str, int] = {start_id: 0}

        while queue and len(facts) < limit:
            node_id, depth = queue.popleft()
            if depth >= max_hops:
                continue

            candidates: list[tuple[Relationship, str]] = []
            if direction in ("out", "both"):
                for r in self._out.get(node_id, []):
                    candidates.append((r, r.target_entity_id))
            if direction in ("in", "both"):
                for r in self._in.get(node_id, []):
                    candidates.append((r, r.source_entity_id))

            for rel, next_id in candidates:
                rtype = rel.relationship_type.value
                if rtype == "MENTIONED_IN":
                    continue
                if rel_types is not None and rtype not in rel_types:
                    continue
                if not self._allowed(rel, access, documents):
                    continue
                ekey = (rel.source_entity_id, rel.target_entity_id, rtype, rel.source_chunk_id)
                if ekey not in visited_edges:
                    visited_edges.add(ekey)
                    facts.append(self._to_fact(rel, hop=depth + 1))
                if next_id not in seen_depth and depth + 1 <= max_hops:
                    seen_depth[next_id] = depth + 1
                    queue.append((next_id, depth + 1))
                if len(facts) >= limit:
                    break

        return facts

    def _shortest_path(
        self,
        start_id: str,
        target_id: str,
        max_hops: int,
        access: AccessContext,
        documents: dict[str, Document],
    ) -> list[GraphFact]:
        if start_id not in self.entities or target_id not in self.entities:
            return []
        queue: deque[tuple[str, list[Relationship]]] = deque([(start_id, [])])
        visited: set[str] = {start_id}
        while queue:
            cur, path = queue.popleft()
            if len(path) >= max_hops:
                continue
            neighbors: list[tuple[Relationship, str]] = [
                (r, r.target_entity_id) for r in self._out.get(cur, [])
            ] + [
                (r, r.source_entity_id) for r in self._in.get(cur, [])
            ]
            for rel, nxt in neighbors:
                if rel.relationship_type.value == "MENTIONED_IN":
                    continue
                if not self._allowed(rel, access, documents):
                    continue
                new_path = path + [rel]
                if nxt == target_id:
                    return [self._to_fact(r, hop=i + 1) for i, r in enumerate(new_path)]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, new_path))
        return []

    def run_template(
        self,
        template_name: str,
        params: dict[str, Any],
        access: AccessContext,
        documents: dict[str, Document],
    ) -> list[GraphPath]:
        if template_name not in self.templates:
            raise ValueError(f"Unapproved graph query template: '{template_name}'")

        entity_id = str(params.get("entity_id") or "")
        target_entity_id = str(params.get("target_entity_id") or "")
        max_hops = min(int(params.get("max_hops") or 3), 4)
        limit = min(int(params.get("limit") or 50), 120)

        paths: list[GraphPath] = []
        if template_name == "entity_lookup":
            facts = self._bfs(entity_id, direction="both", rel_types=None, max_hops=1, limit=limit, access=access, documents=documents)
            if facts:
                paths.append(self._make_path(template_name, facts))

        elif template_name == "entity_owners":
            facts = self._bfs(entity_id, direction="in", rel_types={"OWNS", "PART_OF"}, max_hops=2, limit=limit, access=access, documents=documents)
            if facts:
                paths.append(self._make_path(template_name, facts))

        elif template_name == "company_portfolio":
            facts = self._bfs(entity_id, direction="out", rel_types={"OWNS", "PART_OF"}, max_hops=2, limit=limit, access=access, documents=documents)
            if facts:
                paths.append(self._make_path(template_name, facts))

        elif template_name == "company_blast_radius":
            owned = self._bfs(entity_id, direction="out", rel_types={"OWNS"}, max_hops=2, limit=limit, access=access, documents=documents)
            facts = list(owned)
            for f in owned:
                facts.extend(
                    self._bfs(
                        f.target_id,
                        direction="in",
                        rel_types={"DEPENDS_ON", "USES", "PART_OF"},
                        max_hops=max_hops,
                        limit=limit,
                        access=access,
                        documents=documents,
                    )
                )
            if facts:
                paths.append(self._make_path(template_name, facts[:limit]))

        elif template_name == "reverse_dependencies":
            facts = self._bfs(
                entity_id,
                direction="in",
                rel_types={"DEPENDS_ON", "USES", "PART_OF"},
                max_hops=max_hops,
                limit=limit,
                access=access,
                documents=documents,
            )
            if facts:
                paths.append(self._make_path(template_name, facts))

        elif template_name == "dependencies_transitive":
            facts = self._bfs(
                entity_id,
                direction="out",
                rel_types={"DEPENDS_ON", "USES"},
                max_hops=max_hops,
                limit=limit,
                access=access,
                documents=documents,
            )
            # Also attach any AFFECTED_BY / FIXED_IN on discovered dependencies
            extra: list[GraphFact] = []
            seen_nodes = {entity_id} | {f.target_id for f in facts}
            for nid in list(seen_nodes):
                extra.extend(
                    self._bfs(nid, direction="out", rel_types={"AFFECTED_BY"}, max_hops=1, limit=10, access=access, documents=documents)
                )
            combined = (facts + extra)[:limit]
            if combined:
                paths.append(self._make_path(template_name, combined))

        elif template_name == "entity_vulnerabilities":
            deps = self._bfs(entity_id, direction="out", rel_types={"DEPENDS_ON", "USES"}, max_hops=max_hops, limit=limit, access=access, documents=documents)
            nodes = {entity_id} | {f.target_id for f in deps}
            vulns: list[GraphFact] = []
            for nid in nodes:
                vulns.extend(self._bfs(nid, direction="out", rel_types={"AFFECTED_BY"}, max_hops=1, limit=15, access=access, documents=documents))
            fixes: list[GraphFact] = []
            for vf in vulns:
                fixes.extend(self._bfs(vf.target_id, direction="out", rel_types={"FIXED_IN"}, max_hops=1, limit=5, access=access, documents=documents))
            combined = (deps + vulns + fixes)[:limit]
            if combined:
                paths.append(self._make_path(template_name, combined))

        elif template_name == "vuln_fix":
            aff = self._bfs(entity_id, direction="in", rel_types={"AFFECTED_BY"}, max_hops=1, limit=limit, access=access, documents=documents)
            fixes = self._bfs(entity_id, direction="out", rel_types={"FIXED_IN"}, max_hops=1, limit=10, access=access, documents=documents)
            combined = (aff + fixes)[:limit]
            if combined:
                paths.append(self._make_path(template_name, combined))

        elif template_name == "vuln_blast_radius":
            fixes = self._bfs(entity_id, direction="out", rel_types={"FIXED_IN"}, max_hops=1, limit=5, access=access, documents=documents)
            affected = self._bfs(entity_id, direction="in", rel_types={"AFFECTED_BY"}, max_hops=1, limit=25, access=access, documents=documents)
            blast: list[GraphFact] = list(affected) + list(fixes)
            for af in affected:
                blast.extend(
                    self._bfs(
                        af.source_id,
                        direction="in",
                        rel_types={"DEPENDS_ON", "USES", "PART_OF"},
                        max_hops=max_hops,
                        limit=limit,
                        access=access,
                        documents=documents,
                    )
                )
            if blast:
                paths.append(self._make_path(template_name, blast[:limit]))

        elif template_name == "impact_owners":
            # Walk backward across AFFECTED_BY / DEPENDS_ON / USES / PART_OF, then find owning companies
            impacted = self._bfs(
                entity_id,
                direction="in",
                rel_types={"AFFECTED_BY", "DEPENDS_ON", "USES", "PART_OF"},
                max_hops=max_hops,
                limit=limit,
                access=access,
                documents=documents,
            )
            nodes = {entity_id} | {f.source_id for f in impacted}
            owners: list[GraphFact] = []
            for nid in nodes:
                owners.extend(
                    self._bfs(nid, direction="in", rel_types={"OWNS", "PART_OF"}, max_hops=2, limit=15, access=access, documents=documents)
                )
            combined = (impacted + owners)[:limit]
            if combined:
                paths.append(self._make_path(template_name, combined))

        elif template_name == "standard_implementers":
            facts = self._bfs(entity_id, direction="in", rel_types={"IMPLEMENTS"}, max_hops=1, limit=limit, access=access, documents=documents)
            if facts:
                paths.append(self._make_path(template_name, facts))

        elif template_name == "standards_impact":
            consumers = self._bfs(
                entity_id,
                direction="in",
                rel_types={"DEPENDS_ON", "USES", "PART_OF", "AFFECTED_BY"},
                max_hops=max_hops,
                limit=limit,
                access=access,
                documents=documents,
            )
            nodes = {entity_id} | {f.source_id for f in consumers}
            stds: list[GraphFact] = []
            for nid in nodes:
                stds.extend(self._bfs(nid, direction="out", rel_types={"IMPLEMENTS"}, max_hops=1, limit=10, access=access, documents=documents))
            combined = (consumers + stds)[:limit]
            if combined:
                paths.append(self._make_path(template_name, combined))

        elif template_name == "entity_comparison":
            f1 = self._bfs(entity_id, direction="both", rel_types=None, max_hops=1, limit=limit // 2, access=access, documents=documents)
            f2 = (
                self._bfs(target_entity_id, direction="both", rel_types=None, max_hops=1, limit=limit // 2, access=access, documents=documents)
                if target_entity_id
                else []
            )
            if f1:
                paths.append(self._make_path(template_name, f1))
            if f2:
                paths.append(self._make_path(template_name, f2))

        elif template_name == "shortest_path":
            sp = self._shortest_path(entity_id, target_entity_id, max_hops=max(max_hops, 4), access=access, documents=documents)
            if sp:
                paths.append(self._make_path(template_name, sp))

        elif template_name == "entity_neighborhood":
            facts = self._bfs(entity_id, direction="both", rel_types=None, max_hops=min(max_hops, 2), limit=limit, access=access, documents=documents)
            if facts:
                paths.append(self._make_path(template_name, facts))

        return paths

    def stats(self) -> dict[str, Any]:
        non_doc_nodes = [e for e in self.entities.values() if e.entity_type.value != "Document"]
        non_prov_rels = [r for r in self.relationships if r.relationship_type.value != "MENTIONED_IN"]
        by_type: dict[str, int] = {}
        for e in non_doc_nodes:
            by_type[e.entity_type.value] = by_type.get(e.entity_type.value, 0) + 1
        by_rel: dict[str, int] = {}
        for r in non_prov_rels:
            by_rel[r.relationship_type.value] = by_rel.get(r.relationship_type.value, 0) + 1
        return {
            "backend": "local",
            "total_nodes": len(self.entities),
            "domain_entities": len(non_doc_nodes),
            "total_relationships": len(self.relationships),
            "domain_relationships": len(non_prov_rels),
            "entities_by_type": by_type,
            "relationships_by_type": by_rel,
        }

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None


class Neo4jGraphRepository:
    """Production Neo4j 5+ repository using uniqueness constraints, MERGE, and parameterized templates."""

    def __init__(self, uri: str, user: str, password: str, database: str, templates_path: Path) -> None:
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        self.templates = load_cypher_templates(templates_path)

    def clear(self) -> None:
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def ensure_constraints(self) -> None:
        with self.driver.session(database=self.database) as session:
            for stmt in NEO4J_CONSTRAINT_STATEMENTS:
                session.run(stmt)

    def upsert_graph(self, entities: list[Entity], relationships: list[Relationship]) -> None:
        self.ensure_constraints()
        with self.driver.session(database=self.database) as session:
            for ent in entities:
                label = ent.entity_type.value
                session.run(
                    f"MERGE (n:{label}:Entity {{id: $id}}) "
                    "SET n.canonical_name = $name, n.aliases = $aliases, "
                    "n.confidence = $conf, n.last_seen = $last_seen",
                    id=ent.id,
                    name=ent.canonical_name,
                    aliases=ent.aliases,
                    conf=ent.confidence,
                    last_seen=ent.last_seen,
                )
            for rel in relationships:
                rtype = rel.relationship_type.value
                session.run(
                    "MATCH (a {id: $src}), (b {id: $tgt}) "
                    f"MERGE (a)-[r:{rtype} {{source_chunk_id: $chunk_id}}]->(b) "
                    "SET r.document_id = $doc_id, r.confidence = $conf, "
                    "r.extraction_model = $model, r.created_at = $created_at",
                    src=rel.source_entity_id,
                    tgt=rel.target_entity_id,
                    chunk_id=rel.source_chunk_id,
                    doc_id=rel.document_id,
                    conf=rel.confidence,
                    model=rel.extraction_model,
                    created_at=rel.created_at,
                )

    @staticmethod
    def _rel_allowed(rel: Any, access: AccessContext, documents: dict[str, Document]) -> bool:
        # Fail-closed ACL check: missing or unauthorized document blocks edge exposure
        doc_id = rel.get("document_id", "")
        doc = documents.get(doc_id)
        if doc is None:
            return False
        return access.can_access(doc.tenant_id, doc.visibility, doc.allowed_roles)

    @staticmethod
    def _rel_to_fact(rel: Any, hop: int = 1) -> GraphFact:
        snode, enode = rel.start_node, rel.end_node
        return GraphFact(
            source_id=snode.get("id", ""),
            source_name=snode.get("canonical_name", ""),
            source_type=next((lb for lb in snode.labels if lb != "Entity"), "Entity"),
            relationship_type=rel.type,
            target_id=enode.get("id", ""),
            target_name=enode.get("canonical_name", ""),
            target_type=next((lb for lb in enode.labels if lb != "Entity"), "Entity"),
            source_chunk_id=rel.get("source_chunk_id", ""),
            document_id=rel.get("document_id", ""),
            confidence=float(rel.get("confidence", 1.0)),
            hop=hop,
        )

    def run_template(
        self,
        template_name: str,
        params: dict[str, Any],
        access: AccessContext,
        documents: dict[str, Document],
    ) -> list[GraphPath]:
        if template_name not in self.templates:
            raise ValueError(f"Unapproved graph query template: '{template_name}'")
        cypher = self.templates[template_name]["cypher"]
        safe_params = {
            "entity_id": params.get("entity_id", ""),
            "target_entity_id": params.get("target_entity_id", ""),
            "max_hops": min(int(params.get("max_hops", 3)), 4),
            "limit": min(int(params.get("limit", 50)), 120),
        }
        paths: list[GraphPath] = []
        triple_edges: list[GraphFact] = []
        triple_nodes: dict[str, dict[str, str]] = {}
        seen_rel_keys: set[tuple[str, str, str, str]] = set()

        with self.driver.session(database=self.database) as session:
            result = session.run(cypher, **safe_params)
            for record in result:
                # 1. Handle Path results (path, fix_path)
                found_path = False
                for col_key in ("path", "fix_path"):
                    path_obj = record.get(col_key) if col_key in record.keys() else None
                    if path_obj is None or not hasattr(path_obj, "relationships"):
                        continue
                    found_path = True
                    edges: list[GraphFact] = []
                    allowed = True
                    for i, rel in enumerate(path_obj.relationships):
                        if not self._rel_allowed(rel, access, documents):
                            allowed = False
                            break
                        edges.append(self._rel_to_fact(rel, hop=i + 1))
                    if allowed and edges:
                        nodes = [
                            {
                                "id": n.get("id", ""),
                                "name": n.get("canonical_name", ""),
                                "type": next((lb for lb in n.labels if lb != "Entity"), "Entity"),
                            }
                            for n in path_obj.nodes
                        ]
                        paths.append(GraphPath(template_name=template_name, nodes=nodes, edges=edges))
                if found_path:
                    continue

                # 2. Handle non-Path triple results (entity_lookup, entity_comparison)
                for rkey in ("r", "ri"):
                    rel = record.get(rkey) if rkey in record.keys() else None
                    if rel is None or not hasattr(rel, "start_node"):
                        continue
                    if not self._rel_allowed(rel, access, documents):
                        continue
                    fact = self._rel_to_fact(rel, hop=1)
                    ekey = (fact.source_id, fact.target_id, fact.relationship_type, fact.source_chunk_id)
                    if ekey not in seen_rel_keys:
                        seen_rel_keys.add(ekey)
                        triple_edges.append(fact)
                        triple_nodes.setdefault(fact.source_id, {"id": fact.source_id, "name": fact.source_name, "type": fact.source_type})
                        triple_nodes.setdefault(fact.target_id, {"id": fact.target_id, "name": fact.target_name, "type": fact.target_type})

        if triple_edges:
            paths.append(GraphPath(template_name=template_name, nodes=list(triple_nodes.values()), edges=triple_edges))
        return paths

    def stats(self) -> dict[str, Any]:
        with self.driver.session(database=self.database) as session:
            n = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            dn = session.run("MATCH (n) WHERE NOT n:Document RETURN count(n) AS c").single()["c"]
            r = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            dr = session.run("MATCH ()-[r]->() WHERE type(r) <> 'MENTIONED_IN' RETURN count(r) AS c").single()["c"]
        return {
            "backend": "neo4j",
            "total_nodes": int(n),
            "domain_entities": int(dn),
            "total_relationships": int(r),
            "domain_relationships": int(dr),
        }

    def ping(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False

    def close(self) -> None:
        self.driver.close()
