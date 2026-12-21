"""Generation metrics kept separate from retrieval metrics (Section 17.4)."""

from __future__ import annotations

from collections.abc import Sequence

from app.models import CitationValidationResult


def citation_correctness(val: CitationValidationResult | None) -> float:
    if val is None or val.checked_count == 0:
        return 1.0
    return val.valid_count / val.checked_count


def answer_term_coverage(answer_text: str, expected_terms: Sequence[str]) -> float:
    if not expected_terms:
        return 1.0
    low = answer_text.lower()
    return sum(1 for t in expected_terms if t.lower() in low) / len(expected_terms)


def refusal_score(answerable: bool, refused: bool, answer_text: str) -> float:
    is_refusal = refused or "cannot answer this question" in answer_text.lower()
    if not answerable:
        return 1.0 if is_refusal else 0.0
    return 0.0 if is_refusal else 1.0
