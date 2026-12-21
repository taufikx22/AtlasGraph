"""Request-scoped tracing with trace_id generation and optional OpenTelemetry hook."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter


def new_trace_id() -> str:
    return uuid.uuid4().hex


@dataclass
class SpanRecord:
    name: str
    duration_ms: float
    attributes: dict[str, object] = field(default_factory=dict)


@dataclass
class TraceCollector:
    trace_id: str = field(default_factory=new_trace_id)
    spans: list[SpanRecord] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, **attributes: object) -> Iterator[SpanRecord]:
        t0 = perf_counter()
        rec = SpanRecord(name=name, duration_ms=0.0, attributes=dict(attributes))
        try:
            yield rec
        finally:
            rec.duration_ms = round((perf_counter() - t0) * 1000.0, 2)
            self.spans.append(rec)
