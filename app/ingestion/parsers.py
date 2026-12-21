"""Markdown section parser preserving heading hierarchy for section-aware chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass(frozen=True)
class ParsedSection:
    ordinal: int
    section_path: str
    text: str


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines without changing meaning."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_markdown_sections(body: str, fallback_title: str = "Document") -> list[ParsedSection]:
    """Split markdown into ordered sections tracking hierarchical heading paths."""
    cleaned = normalize_text(body)
    if not cleaned:
        return []

    sections: list[ParsedSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_path = fallback_title
    ordinal = 0

    def flush() -> None:
        nonlocal ordinal
        block = "\n".join(current_lines).strip()
        if block:
            sections.append(ParsedSection(ordinal=ordinal, section_path=current_path, text=block))
            ordinal += 1
        current_lines.clear()

    for line in cleaned.split("\n"):
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = " > ".join(h for _, h in heading_stack)
        else:
            current_lines.append(line)

    flush()
    return sections
