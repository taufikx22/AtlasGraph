"""CLI script to run reproducible document ingestion, graph extraction, and vector indexing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.service import AtlasGraphService


def main() -> None:
    settings = get_settings()
    service = AtlasGraphService(settings)
    status = service.build_indexes(persist=True)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
