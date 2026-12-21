"""Grounded answer generator supporting both live LLM providers and deterministic synthesis."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.generation.prompts import GROUNDED_SYSTEM_PROMPT
from app.llm.providers import LLMProvider
from app.models import GraphFact, RetrievedChunk


@dataclass
class GeneratedAnswer:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def synthesize_deterministic(
    question: str,
    graph_facts: list[GraphFact],
    chunks: list[RetrievedChunk],
) -> GeneratedAnswer:
    """Zero-cost, deterministic grounded synthesizer citing exact [document_id:chunk_id] sources."""
    if not graph_facts and not chunks:
        msg = "I cannot answer this question based on the authorized corpus."
        return GeneratedAnswer(text=msg, model="deterministic-grounded-v1", input_tokens=0, output_tokens=_approx_tokens(msg), estimated_cost_usd=0.0)

    lines: list[str] = []

    if graph_facts:
        lines.append("Based on the knowledge graph relationships:")
        seen: set[tuple[str, str, str]] = set()
        for f in graph_facts[:12]:
            key = (f.source_id, f.relationship_type, f.target_id)
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                f"- {f.source_name} {f.relationship_type.replace('_', ' ').lower()} {f.target_name} "
                f"[{f.document_id}:{f.source_chunk_id}]"
            )

    if chunks:
        q_words = {
            w for w in re.findall(r"[a-z0-9][a-z0-9._-]*", question.lower()) if len(w) > 2
        }
        evidence_lines: list[str] = []
        for ch in chunks[:4]:
            # Pick the most relevant sentence from each chunk
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", ch.text) if len(s.strip()) > 15]
            if not sents:
                continue
            best = max(
                sents,
                key=lambda s: len(q_words & set(re.findall(r"[a-z0-9][a-z0-9._-]*", s.lower()))),
            )
            evidence_lines.append(f"- {best} [{ch.document_id}:{ch.chunk_id}]")
        if evidence_lines:
            lines.append("Supporting source evidence:" if graph_facts else "From the retrieved documentation:")
            lines.extend(evidence_lines)

    text = "\n".join(lines)
    in_tok = _approx_tokens(question + " ".join(c.text for c in chunks[:4]))
    out_tok = _approx_tokens(text)
    return GeneratedAnswer(
        text=text,
        model="deterministic-grounded-v1",
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=0.0,
    )


def generate_answer(
    question: str,
    context: str,
    graph_facts: list[GraphFact],
    chunks: list[RetrievedChunk],
    *,
    llm: LLMProvider | None = None,
) -> GeneratedAnswer:
    if not graph_facts and not chunks:
        return synthesize_deterministic(question, graph_facts, chunks)

    if llm is not None:
        user_prompt = f"Question: {question}\n\nContext:\n{context}\n\nProvide a concise, fully cited answer."
        resp = llm.generate(GROUNDED_SYSTEM_PROMPT, user_prompt, max_tokens=1000)
        return GeneratedAnswer(
            text=resp.text,
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            estimated_cost_usd=resp.estimated_cost_usd,
        )

    return synthesize_deterministic(question, graph_facts, chunks)
