"""Chunking strategies.

Every strategy returns chunks whose `text` is exactly `document[start:end]`. Keeping character
offsets is what lets the evaluation label relevance once (as gold spans in the source document)
and compare strategies fairly, instead of relabelling for every chunking configuration.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .schemas import Chunk
from .text import Span, line_spans, sentence_spans, trim_span

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_WHITESPACE = re.compile(r"\s")

HeadedSpan = tuple[int, int, str]


def fixed_spans(text: str, size: int = 400, overlap: int = 80) -> list[HeadedSpan]:
    """Sliding character window with overlap, cut at whitespace when possible."""
    spans: list[HeadedSpan] = []
    n, start = len(text), 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = max(text.rfind(" ", start + size // 2, end), text.rfind("\n", start, end))
            if cut > start + size // 2:
                end = cut
        spans.append((start, end, ""))
        if end >= n:
            break
        nxt = end - overlap
        ws = _WHITESPACE.search(text, max(nxt, start + 1), end)
        start = ws.end() if ws else end
    return spans


def _pack(units: list[Span], max_chars: int) -> list[Span]:
    """Greedily merge consecutive units into spans of at most `max_chars`."""
    packed: list[Span] = []
    cur: Span | None = None
    for s, e in units:
        if cur is None:
            cur = (s, e)
        elif e - cur[0] <= max_chars:
            cur = (cur[0], e)
        else:
            packed.append(cur)
            cur = (s, e)
    if cur is not None:
        packed.append(cur)
    return packed


def sentence_packed_spans(text: str, max_chars: int = 400) -> list[HeadedSpan]:
    """Whole sentences packed up to `max_chars`. Ignores document structure."""
    return [(s, e, "") for s, e in _pack(sentence_spans(text), max_chars)]


def section_spans(text: str, max_chars: int = 500) -> list[HeadedSpan]:
    """Split on markdown headings; long sections are split on lines.

    Each chunk carries its heading path (for example "Experience > ML Engineer - Acme"),
    which is prepended at indexing time so a bullet keeps the context of where it came from.
    """
    headings = list(_HEADING.finditer(text))
    if not headings:
        return [(s, e, "") for s, e in _pack(line_spans(text), max_chars)]

    spans: list[HeadedSpan] = []
    if headings[0].start() > 0:
        spans += [(s, e, "") for s, e in _pack(line_spans(text[: headings[0].start()]), max_chars)]

    stack: list[tuple[int, str]] = []
    for i, match in enumerate(headings):
        level, title = len(match.group(1)), match.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        # The level-1 title is usually the candidate's name: noise for retrieval.
        path = " > ".join(t for lv, t in stack if lv > 1) or title

        body_start = match.end()
        body_end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        if not text[body_start:body_end].strip():
            continue
        if body_end - body_start <= max_chars:
            spans.append((body_start, body_end, path))
        else:
            units = [
                (body_start + s, body_start + e) for s, e in line_spans(text[body_start:body_end])
            ]
            spans += [(s, e, path) for s, e in _pack(units, max_chars)]
    return spans


def bullet_spans(text: str) -> list[HeadedSpan]:
    """One chunk per line (a CV bullet), each carrying its heading path as context.

    The finest granularity: retrieval has more candidates to rank, and evidence is precise.
    """
    return section_spans(text, max_chars=0)


CHUNKERS: dict[str, Callable[[str], list[HeadedSpan]]] = {
    "fixed": fixed_spans,
    "sentence": sentence_packed_spans,
    "section": section_spans,
    "bullet": bullet_spans,
}


def chunk_document(doc_id: str, text: str, strategy: str = "section") -> list[Chunk]:
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown chunker {strategy!r}. Options: {sorted(CHUNKERS)}")
    chunks: list[Chunk] = []
    for start, end, heading in CHUNKERS[strategy](text):
        start, end = trim_span(text, start, end)
        if start >= end:
            continue
        chunks.append(
            Chunk(
                id=f"{doc_id}:{len(chunks)}",
                doc_id=doc_id,
                text=text[start:end],
                start=start,
                end=end,
                heading=heading,
            )
        )
    return chunks
