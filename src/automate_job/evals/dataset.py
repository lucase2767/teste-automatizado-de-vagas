"""Loads the retrieval evaluation set.

A case is a job requirement (the query), one CV, and the gold evidence: short snippets that
appear verbatim in that CV. Gold is stored as text and resolved to character spans here, so the
labels do not depend on any chunking strategy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..schemas import Chunk
from ..text import Span


@dataclass(frozen=True)
class Case:
    id: str
    query: str
    query_lang: str
    cv_id: str
    cv_lang: str
    gold: tuple[Span, ...]

    @property
    def pair(self) -> str:
        return f"{self.query_lang}->{self.cv_lang}"


def load_cvs(data_dir: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((data_dir / "cvs").glob("*.md"))}


def load_cases(data_dir: Path, cvs: dict[str, str]) -> list[Case]:
    cases: list[Case] = []
    path = data_dir / "retrieval_cases.jsonl"
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        cv_text = cvs[raw["cv_id"]]
        spans: list[Span] = []
        for snippet in raw["gold"]:
            start = cv_text.find(snippet)
            if start == -1:
                raise ValueError(f"{path.name}:{line_no}: gold snippet not in CV: {snippet!r}")
            if cv_text.find(snippet, start + 1) != -1:
                raise ValueError(f"{path.name}:{line_no}: gold snippet is ambiguous: {snippet!r}")
            spans.append((start, start + len(snippet)))
        cases.append(
            Case(
                id=raw["id"],
                query=raw["query"],
                query_lang=raw["query_lang"],
                cv_id=raw["cv_id"],
                cv_lang=raw["cv_id"].split("_")[1],
                gold=tuple(spans),
            )
        )
    return cases


def covered_gold(chunk: Chunk, gold: tuple[Span, ...], min_overlap: float = 0.5) -> set[int]:
    """Indices of the gold spans this chunk covers (at least half of the span's characters)."""
    covered: set[int] = set()
    for i, (start, end) in enumerate(gold):
        overlap = min(chunk.end, end) - max(chunk.start, start)
        if overlap >= min_overlap * (end - start):
            covered.add(i)
    return covered
