"""Loaders for golden evaluation datasets and labeled entity-resolution pairs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    return load_jsonl(path)


def load_er_pairs(path: Path) -> list[dict[str, Any]]:
    return load_jsonl(path)
