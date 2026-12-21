-- AtlasGraph PostgreSQL + pgvector schema migration (v1)
-- Shares chunk_id with Neo4j relationship provenance and evaluation logs.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    source_uri      TEXT NOT NULL,
    title           TEXT NOT NULL,
    document_type   TEXT NOT NULL DEFAULT 'general',
    published_at    TEXT NOT NULL DEFAULT '',
    content_hash    TEXT NOT NULL,
    version         TEXT NOT NULL DEFAULT '1.0',
    visibility      TEXT NOT NULL DEFAULT 'internal',
    tenant_id       TEXT NOT NULL DEFAULT 'meridian',
    allowed_roles   TEXT[] NOT NULL DEFAULT ARRAY['engineer','analyst','security_admin'],
    retrieved_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS vector_chunks (
    chunk_id        TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_path    TEXT NOT NULL,
    text            TEXT NOT NULL,
    entity_ids      TEXT[] NOT NULL DEFAULT '{}',
    visibility      TEXT NOT NULL DEFAULT 'internal',
    tenant_id       TEXT NOT NULL DEFAULT 'meridian',
    allowed_roles   TEXT[] NOT NULL DEFAULT ARRAY['engineer','analyst','security_admin'],
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector(384) NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW cosine index (tune m / ef_construction for corpus size; ef_search at query time)
CREATE INDEX IF NOT EXISTS vector_chunks_hnsw_idx
    ON vector_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ACL & metadata filtering indexes
CREATE INDEX IF NOT EXISTS vector_chunks_acl_idx
    ON vector_chunks (tenant_id, visibility);

CREATE INDEX IF NOT EXISTS vector_chunks_roles_gin_idx
    ON vector_chunks USING gin (allowed_roles);

CREATE INDEX IF NOT EXISTS vector_chunks_entities_gin_idx
    ON vector_chunks USING gin (entity_ids);
