"""Ontology loader and strict schema validator for entities and relationships."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class OntologySchema:
    version: str
    entity_types: set[str]
    relationship_rules: dict[str, tuple[set[str], set[str]]]
    resolution_rules: dict[str, Any]

    def validate_entity_type(self, entity_type: str) -> bool:
        return entity_type in self.entity_types

    def validate_relationship(
        self, rel_type: str, source_type: str, target_type: str
    ) -> tuple[bool, str]:
        if rel_type not in self.relationship_rules:
            return False, f"Unknown relationship type '{rel_type}'"
        allowed_src, allowed_tgt = self.relationship_rules[rel_type]
        if source_type not in allowed_src:
            return False, f"Source type '{source_type}' not allowed for {rel_type}"
        if target_type not in allowed_tgt:
            return False, f"Target type '{target_type}' not allowed for {rel_type}"
        return True, "ok"


def load_ontology(path: Path) -> OntologySchema:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    entity_types = set((raw.get("entity_types") or {}).keys())
    relationship_rules: dict[str, tuple[set[str], set[str]]] = {}
    for rel_name, spec in (raw.get("relationship_types") or {}).items():
        relationship_rules[rel_name] = (
            set(spec.get("source_types") or []),
            set(spec.get("target_types") or []),
        )
    return OntologySchema(
        version=str(raw.get("version") or "1.0.0"),
        entity_types=entity_types,
        relationship_rules=relationship_rules,
        resolution_rules=dict(raw.get("resolution_rules") or {}),
    )
