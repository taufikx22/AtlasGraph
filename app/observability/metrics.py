"""Prometheus-compatible metrics registry with histogram buckets for latency distributions."""

from __future__ import annotations

import threading
from collections import defaultdict

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class MetricsRegistry:
    """Thread-safe metrics exporter producing valid Prometheus text exposition format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total: dict[tuple[str, str], int] = defaultdict(int)
        self.requests_failed_total: dict[str, int] = defaultdict(int)
        self.citation_failures_total: int = 0
        self.tokens_total: dict[str, int] = defaultdict(int)
        self.estimated_cost_usd_total: float = 0.0
        self.router_confidence_sum: float = 0.0
        self.router_confidence_count: int = 0
        self.histograms: dict[str, dict[str, object]] = {}
        for name in (
            "atlasgraph_request_latency_seconds",
            "atlasgraph_vector_latency_seconds",
            "atlasgraph_graph_latency_seconds",
            "atlasgraph_generation_latency_seconds",
        ):
            self.histograms[name] = {
                "buckets": {b: 0 for b in LATENCY_BUCKETS},
                "sum": 0.0,
                "count": 0,
            }

    def observe_latency(self, name: str, seconds: float) -> None:
        with self._lock:
            h = self.histograms[name]
            buckets: dict[float, int] = h["buckets"]  # type: ignore[assignment]
            for b in LATENCY_BUCKETS:
                if seconds <= b:
                    buckets[b] += 1
            h["sum"] = float(h["sum"]) + seconds  # type: ignore[arg-type]
            h["count"] = int(h["count"]) + 1  # type: ignore[arg-type]

    def record_query(
        self,
        *,
        route: str,
        status: str,
        route_confidence: float,
        total_ms: float,
        vector_ms: float,
        graph_ms: float,
        generation_ms: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        citation_failed: bool,
    ) -> None:
        with self._lock:
            self.requests_total[(route, status)] += 1
            if status != "ok":
                self.requests_failed_total[route] += 1
            if citation_failed:
                self.citation_failures_total += 1
            self.tokens_total["input"] += input_tokens
            self.tokens_total["output"] += output_tokens
            self.estimated_cost_usd_total += cost_usd
            self.router_confidence_sum += route_confidence
            self.router_confidence_count += 1

        self.observe_latency("atlasgraph_request_latency_seconds", total_ms / 1000.0)
        if vector_ms > 0:
            self.observe_latency("atlasgraph_vector_latency_seconds", vector_ms / 1000.0)
        if graph_ms > 0:
            self.observe_latency("atlasgraph_graph_latency_seconds", graph_ms / 1000.0)
        if generation_ms > 0:
            self.observe_latency("atlasgraph_generation_latency_seconds", generation_ms / 1000.0)

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP atlasgraph_requests_total Total queries processed by route and status.")
            lines.append("# TYPE atlasgraph_requests_total counter")
            for (route, status), val in sorted(self.requests_total.items()):
                lines.append(f'atlasgraph_requests_total{{route="{route}",status="{status}"}} {val}')

            lines.append("# HELP atlasgraph_requests_failed_total Failed queries by route.")
            lines.append("# TYPE atlasgraph_requests_failed_total counter")
            for route, val in sorted(self.requests_failed_total.items()):
                lines.append(f'atlasgraph_requests_failed_total{{route="{route}"}} {val}')

            lines.append("# HELP atlasgraph_citation_failures_total Responses containing invalid citations.")
            lines.append("# TYPE atlasgraph_citation_failures_total counter")
            lines.append(f"atlasgraph_citation_failures_total {self.citation_failures_total}")

            lines.append("# HELP atlasgraph_tokens_total Total LLM tokens processed.")
            lines.append("# TYPE atlasgraph_tokens_total counter")
            for kind, val in sorted(self.tokens_total.items()):
                lines.append(f'atlasgraph_tokens_total{{type="{kind}"}} {val}')

            lines.append("# HELP atlasgraph_estimated_cost_usd_total Cumulative estimated LLM cost in USD.")
            lines.append("# TYPE atlasgraph_estimated_cost_usd_total counter")
            lines.append(f"atlasgraph_estimated_cost_usd_total {self.estimated_cost_usd_total:.6f}")

            avg_conf = (
                self.router_confidence_sum / self.router_confidence_count
                if self.router_confidence_count
                else 0.0
            )
            lines.append("# HELP atlasgraph_router_confidence Average query router confidence.")
            lines.append("# TYPE atlasgraph_router_confidence gauge")
            lines.append(f"atlasgraph_router_confidence {avg_conf:.4f}")

            for name, h in self.histograms.items():
                lines.append(f"# HELP {name} Latency distribution in seconds.")
                lines.append(f"# TYPE {name} histogram")
                buckets: dict[float, int] = h["buckets"]  # type: ignore[assignment]
                for b in LATENCY_BUCKETS:
                    lines.append(f'{name}_bucket{{le="{b}"}} {buckets[b]}')
                lines.append(f'{name}_bucket{{le="+Inf"}} {h["count"]}')
                lines.append(f"{name}_sum {float(h['sum']):.6f}")  # type: ignore[arg-type]
                lines.append(f"{name}_count {h['count']}")

        return "\n".join(lines) + "\n"
