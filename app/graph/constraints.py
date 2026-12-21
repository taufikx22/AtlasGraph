"""Neo4j schema constraints and index DDL applied idempotently before ingestion."""

from __future__ import annotations

from app.models import EntityType

NEO4J_CONSTRAINT_STATEMENTS: list[str] = [
    f"CREATE CONSTRAINT {et.value.lower()}_id_unique IF NOT EXISTS "
    f"FOR (n:{et.value}) REQUIRE n.id IS UNIQUE"
    for et in EntityType
] + [
    "CREATE INDEX entity_canonical_name_idx IF NOT EXISTS FOR (n:Entity) ON (n.canonical_name)",
    "CREATE INDEX document_tenant_idx IF NOT EXISTS FOR (d:Document) ON (d.tenant_id, d.visibility)",
]
