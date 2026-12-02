"""Structure-aware Markdown chunking with stable chunk identifiers."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    workspace_id: str
    doc_title: str
    section_heading: str
    content: str
    token_estimate: int


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")


def estimate_tokens(text: str) -> int:
    """Return a stable, inexpensive approximation suitable for chunk sizing."""
    return max(1, math.ceil(len(text) / 4))


def _is_table_row(line: str) -> bool:
    return "|" in line and line.strip().startswith("|")


def _markdown_blocks(lines: list[str]) -> list[str]:
    """Group paragraphs and complete Markdown tables as indivisible blocks."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    i = 0

    def flush() -> None:
        if current:
            blocks.append("\n".join(current).strip())
            current.clear()

    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            current.append(line)
            in_fence = not in_fence
            i += 1
            continue
        if not in_fence and not line.strip():
            flush()
            i += 1
            continue
        if (
            not in_fence
            and _is_table_row(line)
            and i + 1 < len(lines)
            and _TABLE_SEPARATOR.match(lines[i + 1])
        ):
            flush()
            table = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and _is_table_row(lines[i]):
                table.append(lines[i])
                i += 1
            blocks.append("\n".join(table))
            continue
        current.append(line)
        i += 1
    flush()
    return [block for block in blocks if block]


def _split_oversized_block(block: str, max_tokens: int) -> list[str]:
    """Split long prose on sentence/word boundaries; table blocks stay intact."""
    if estimate_tokens(block) <= max_tokens or (
        "|" in block and "\n" in block
    ):
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+", block)
    result: list[str] = []
    current = ""
    for sentence in sentences:
        if estimate_tokens(sentence) > max_tokens:
            words = sentence.split()
            piece = ""
            for word in words:
                candidate = f"{piece} {word}".strip()
                if piece and estimate_tokens(candidate) > max_tokens:
                    result.append(piece)
                    piece = word
                else:
                    piece = candidate
            if piece:
                if current:
                    result.append(current)
                    current = ""
                result.append(piece)
            continue
        candidate = f"{current} {sentence}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            result.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        result.append(current)
    return result


def chunk_markdown(
    markdown: str,
    doc_title: str,
    workspace_id: str,
    max_tokens: int = 450,
) -> list[Chunk]:
    """Chunk Markdown by heading, retaining tables and adding source context."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")

    sections: list[tuple[str, list[str]]] = []
    heading = "Introduction"
    section_lines: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            sections.append((heading, section_lines))
            heading = match.group(2).strip()
            section_lines = []
        else:
            section_lines.append(line)
    sections.append((heading, section_lines))

    chunks: list[Chunk] = []
    for section_heading, lines in sections:
        context = f"[{doc_title} > {section_heading}]"
        groups: list[str] = []
        current: list[str] = []
        for block in _markdown_blocks(lines):
            for part in _split_oversized_block(block, max_tokens):
                candidate = "\n\n".join([*current, part]).strip()
                if current and estimate_tokens(f"{context}\n\n{candidate}") > max_tokens:
                    groups.append("\n\n".join(current).strip())
                    current = [part]
                else:
                    current.append(part)
        if current:
            groups.append("\n\n".join(current).strip())

        for body in groups:
            content = f"{context}\n\n{body}".strip()
            digest = hashlib.sha256(
                f"{workspace_id}\0{doc_title}\0{section_heading}\0{body}".encode()
            ).hexdigest()[:16]
            chunks.append(
                Chunk(
                    id=f"chunk_{digest}",
                    workspace_id=workspace_id,
                    doc_title=doc_title,
                    section_heading=section_heading,
                    content=content,
                    token_estimate=estimate_tokens(content),
                )
            )
    return chunks
