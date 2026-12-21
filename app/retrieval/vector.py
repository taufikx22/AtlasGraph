"""Vector store protocol with Local (NumPy cosine) and PostgreSQL + pgvector HNSW backends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.models import AccessContext, Document, RetrievedChunk, VectorRecord
from app.retrieval.embeddings import Embedder


class VectorStore(Protocol):
    def upsert_documents(self, documents: list[Document]) -> None: ...
    def index(self, records: list[VectorRecord], embeddings: np.ndarray) -> None: ...
    def search(
        self, query_embedding: np.ndarray, top_k: int, access: AccessContext
    ) -> list[RetrievedChunk]: ...
    def count(self) -> int: ...
    def ping(self) -> bool: ...


class LocalVectorStore:
    """Exact cosine similarity store sharing chunk_id provenance and ACL pre-filtering."""

    def __init__(self, persist_dir: Path | None = None) -> None:
        self.persist_dir = persist_dir
        self.records: list[VectorRecord] = []
        self.embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    def upsert_documents(self, documents: list[Document]) -> None:
        return None

    def index(self, records: list[VectorRecord], embeddings: np.ndarray) -> None:
        self.records = list(records)
        arr = np.asarray(embeddings, dtype=np.float32)
        if len(arr) > 0:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        self.embeddings = arr

    def save(self, persist_dir: Path | None = None) -> None:
        target = persist_dir or self.persist_dir
        if target is None:
            return
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "embeddings.npy", self.embeddings)
        (target / "records.json").write_text(
            json.dumps([r.model_dump() for r in self.records], indent=2), encoding="utf-8"
        )

    def load(self, persist_dir: Path | None = None) -> bool:
        target = persist_dir or self.persist_dir
        if target is None:
            return False
        emb_path = target / "embeddings.npy"
        rec_path = target / "records.json"
        if not emb_path.exists() or not rec_path.exists():
            return False
        self.embeddings = np.load(emb_path)
        raw = json.loads(rec_path.read_text(encoding="utf-8"))
        self.records = [VectorRecord.model_validate(r) for r in raw]
        return True

    def search(
        self, query_embedding: np.ndarray, top_k: int, access: AccessContext
    ) -> list[RetrievedChunk]:
        if len(self.records) == 0 or self.embeddings.size == 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        qnorm = np.linalg.norm(q)
        if qnorm > 0:
            q = q / qnorm
        scores = self.embeddings @ q

        candidates: list[tuple[float, VectorRecord]] = []
        for idx, rec in enumerate(self.records):
            meta = rec.metadata
            if not access.can_access(
                str(meta.get("tenant_id", "meridian")),
                str(meta.get("visibility", "internal")),
                list(meta.get("allowed_roles", [])),
            ):
                continue
            candidates.append((float(scores[idx]), rec))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=rec.chunk_id,
                document_id=rec.document_id,
                section_path=rec.section_path,
                text=rec.text,
                score=round(score, 5),
                source="vector",
                entity_ids=rec.entity_ids,
                metadata=rec.metadata,
            )
            for score, rec in candidates[:top_k]
        ]

    def count(self) -> int:
        return len(self.records)

    def ping(self) -> bool:
        return True


class PgVectorStore:
    """Production PostgreSQL + pgvector HNSW backend with FK-safe doc upserts and ACL filtering."""

    def __init__(self, dsn: str, ef_search: int = 64, expected_dim: int = 384) -> None:
        self.dsn = dsn
        self.ef_search = max(1, min(1000, int(ef_search)))
        self.expected_dim = int(expected_dim)

    def upsert_documents(self, documents: list[Document]) -> None:
        """Upsert authoritative document rows before indexing vector_chunks (FK requirement)."""
        if not documents:
            return
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                for doc in documents:
                    cur.execute(
                        """
                        INSERT INTO documents (
                            id, source_uri, title, document_type, published_at,
                            content_hash, version, visibility, tenant_id, allowed_roles
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            source_uri = EXCLUDED.source_uri,
                            title = EXCLUDED.title,
                            document_type = EXCLUDED.document_type,
                            published_at = EXCLUDED.published_at,
                            content_hash = EXCLUDED.content_hash,
                            version = EXCLUDED.version,
                            visibility = EXCLUDED.visibility,
                            tenant_id = EXCLUDED.tenant_id,
                            allowed_roles = EXCLUDED.allowed_roles
                        """,
                        (
                            doc.id,
                            doc.source_uri,
                            doc.title,
                            doc.document_type,
                            doc.published_at,
                            doc.content_hash,
                            doc.version,
                            doc.visibility,
                            doc.tenant_id,
                            doc.allowed_roles,
                        ),
                    )
            conn.commit()

    def index(self, records: list[VectorRecord], embeddings: np.ndarray) -> None:
        if len(records) == 0:
            return
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: got {arr.shape}, expected (*, {self.expected_dim}) for pgvector schema."
            )
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                for rec, emb in zip(records, arr, strict=True):
                    vec_str = "[" + ",".join(f"{float(v):.6f}" for v in emb.tolist()) + "]"
                    cur.execute(
                        """
                        INSERT INTO vector_chunks (
                            chunk_id, document_id, section_path, text,
                            entity_ids, visibility, tenant_id, allowed_roles, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            text = EXCLUDED.text,
                            entity_ids = EXCLUDED.entity_ids,
                            visibility = EXCLUDED.visibility,
                            tenant_id = EXCLUDED.tenant_id,
                            allowed_roles = EXCLUDED.allowed_roles,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            rec.chunk_id,
                            rec.document_id,
                            rec.section_path,
                            rec.text,
                            rec.entity_ids,
                            str(rec.metadata.get("visibility", "internal")),
                            str(rec.metadata.get("tenant_id", "meridian")),
                            list(rec.metadata.get("allowed_roles", [])),
                            json.dumps(rec.metadata),
                            vec_str,
                        ),
                    )
            conn.commit()

    def search(
        self, query_embedding: np.ndarray, top_k: int, access: AccessContext
    ) -> list[RetrievedChunk]:
        import psycopg

        vec_str = "[" + ",".join(f"{float(v):.6f}" for v in query_embedding.reshape(-1).tolist()) + "]"
        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}")
                cur.execute(
                    """
                    SELECT chunk_id, document_id, section_path, text, entity_ids, metadata,
                           1 - (embedding <=> %s::vector) AS cosine_score
                    FROM vector_chunks
                    WHERE (visibility = 'public'
                           OR (tenant_id = %s AND (cardinality(allowed_roles) = 0 OR allowed_roles && %s::text[])))
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_str, access.tenant_id, access.roles, vec_str, top_k),
                )
                rows = cur.fetchall()
        return [
            RetrievedChunk(
                chunk_id=r[0],
                document_id=r[1],
                section_path=r[2],
                text=r[3],
                entity_ids=list(r[4] or []),
                metadata=dict(r[5] or {}),
                score=round(float(r[6]), 5),
                source="vector",
            )
            for r in rows
        ]

    def count(self) -> int:
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM vector_chunks")
                return int(cur.fetchone()[0])

    def ping(self) -> bool:
        import psycopg

        try:
            # psycopg natively preserves TLS params such as ?sslmode=require in self.dsn
            with psycopg.connect(self.dsn, connect_timeout=5) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    return cur.fetchone()[0] == 1
        except Exception:
            return False


class VectorRetriever:
    """High-level wrapper encoding queries and querying the configured VectorStore."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, question: str, top_k: int, access: AccessContext) -> list[RetrievedChunk]:
        q_emb = self.embedder.embed([question])[0]
        return self.store.search(q_emb, top_k=top_k, access=access)


def build_vector_records(
    chunks: list[Any], chunk_entity_map: dict[str, list[str]]
) -> list[VectorRecord]:
    return [
        VectorRecord(
            chunk_id=c.id,
            document_id=c.document_id,
            section_path=c.section_path,
            text=c.text,
            entity_ids=chunk_entity_map.get(c.id, []),
            metadata=c.metadata,
        )
        for c in chunks
    ]
