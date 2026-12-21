"""CI regression gate comparing latest benchmark metrics against evals/baselines/baseline.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def check_regression(
    baseline_path: Path,
    report_path: Path,
    *,
    tolerance: float = 0.03,
) -> tuple[bool, list[str]]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    checks = {
        "hybrid_recall_at_k": report["modes"]["hybrid"]["overall"]["recall_at_k"],
        "hybrid_evidence_coverage": report["modes"]["hybrid"]["overall"]["evidence_coverage"],
        "auto_recall_at_k": report["modes"]["auto"]["overall"]["recall_at_k"],
        "auto_router_accuracy": report["modes"]["auto"]["overall"]["router_accuracy"],
        "auto_refusal_accuracy": report["modes"]["auto"]["overall"]["refusal_accuracy"],
        "citation_correctness": report["modes"]["auto"]["overall"]["citation_correctness"],
        "er_f1": report["entity_resolution"]["with_er"]["f1"],
    }

    lines: list[str] = []
    passed = True
    for metric, current in checks.items():
        base = float(baseline.get(metric, 0.0))
        delta = round(current - base, 4)
        status = "PASS" if delta >= -tolerance else "FAIL"
        if status == "FAIL":
            passed = False
        lines.append(f"{metric:28s} base={base:.4f} curr={current:.4f} delta={delta:+.4f} [{status}]")
    return passed, lines


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    ok, lines = check_regression(
        root / "evals" / "baselines" / "baseline.json",
        root / "evals" / "reports" / "latest_report.json",
    )
    print("\n".join(lines))
    sys.exit(0 if ok else 1)
