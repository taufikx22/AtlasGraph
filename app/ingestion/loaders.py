"""Source document loaders capturing URI, raw content, metadata, and content hash."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse optional YAML frontmatter delimited by --- lines."""
    normalized = raw_text.replace("\r\n", "\n")
    if normalized.startswith("---\n"):
        end_idx = normalized.find("\n---\n", 4)
        if end_idx != -1:
            meta_raw = normalized[4:end_idx]
            body = normalized[end_idx + 5 :].lstrip("\n")
            try:
                parsed = yaml.safe_load(meta_raw) or {}
                if isinstance(parsed, dict):
                    return parsed, body
            except yaml.YAMLError:
                pass
    return {}, normalized


def load_raw_documents(raw_dir: Path) -> list[dict[str, Any]]:
    """Load all Markdown and plain text source documents deterministically by filename."""
    if not raw_dir.exists():
        return []
    files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    records: list[dict[str, Any]] = []
    for path in files:
        raw_text = path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw_text)
        doc_id = str(meta.get("doc_id") or path.stem)
        records.append(
            {
                "doc_id": doc_id,
                "source_uri": str(path.as_posix()),
                "title": str(meta.get("title") or path.stem.replace("_", " ").title()),
                "document_type": str(meta.get("document_type") or "general"),
                "published_at": str(meta.get("published_at") or ""),
                "version": str(meta.get("version") or "1.0"),
                "visibility": str(meta.get("visibility") or "internal"),
                "tenant_id": str(meta.get("tenant_id") or "meridian"),
                "allowed_roles": list(
                    meta.get("allowed_roles") or ["engineer", "analyst", "security_admin"]
                ),
                "content_hash": sha256_text(raw_text),
                "body": body,
            }
        )
    return records
