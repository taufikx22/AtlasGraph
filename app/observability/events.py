"""Structured audit event emitter that omits raw sensitive document contents by default."""

from __future__ import annotations

import logging

from app.config.logging import log_event
from app.models import QueryTrace

audit_logger = logging.getLogger("atlasgraph.audit")


def emit_query_audit(trace: QueryTrace, *, include_raw_question: bool = False) -> None:
    payload = trace.model_dump()
    if not include_raw_question:
        payload["question"] = f"<redacted len={len(trace.question)}>"
    log_event(audit_logger, "query_completed", **payload)
