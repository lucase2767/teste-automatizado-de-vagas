"""Pydantic models shared by the pipeline, the API and the LLM structured outputs."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class RequirementKind(StrEnum):
    must = "must"
    nice = "nice"


class Requirement(BaseModel):
    id: str
    text: str
    kind: RequirementKind = RequirementKind.must


class Chunk(BaseModel):
    """A span of a source document. `text` is always exactly `document[start:end]`."""

    id: str
    doc_id: str
    text: str
    start: int
    end: int
    heading: str = ""  # section path, used as retrieval context only

    @property
    def index_text(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading else self.text


class Status(StrEnum):
    met = "met"
    partial = "partial"
    missing = "missing"


class Evidence(BaseModel):
    chunk_id: str
    quote: str = Field(description="Excerpt copied verbatim from the chunk.")


class Assessment(BaseModel):
    requirement_id: str
    status: Status
    rationale: str
    evidence: list[Evidence] = Field(default_factory=list)


class IssueKind(StrEnum):
    citation = "citation"  # evidence does not exist verbatim in the retrieved chunks
    support = "support"  # evidence exists but does not support the claimed status
    coverage = "coverage"  # a requirement was left without an assessment
    relevance = "relevance"  # one quote is unrelated to the requirement; it is removed


class CriticIssue(BaseModel):
    requirement_id: str
    kind: IssueKind
    problem: str
    quote: str | None = None  # set for relevance issues: the quote to remove

    @property
    def blocking(self) -> bool:
        """Blocking issues send the requirement back to the generator. A relevance issue is
        fixed in place by removing the quote."""
        return self.kind is not IssueKind.relevance


class Revision(BaseModel):
    """How the generator changed one assessment in response to the critic."""

    requirement_id: str
    status_before: Status
    status_after: Status
    quotes_before: list[str]
    quotes_after: list[str]


class CriticRound(BaseModel):
    """One review: what the critic (or the citation check) flagged, and what was revised."""

    round: int  # 0 is the review of the first draft
    reviewer: str  # "citation-check" or the critic model
    issues: list[CriticIssue]
    revisions: list[Revision] = Field(default_factory=list)


class MatchReport(BaseModel):
    score: float = Field(ge=0, le=100)
    language: str
    mode: str  # "llm" or "heuristic"
    requirements: list[Requirement]
    assessments: list[Assessment]
    gaps: list[str]
    suggestions: list[str]
    critic_rounds: int
    critic_model: str | None = None
    unresolved_issues: list[CriticIssue]
    removed_quotes: list[CriticIssue] = Field(default_factory=list)
    critic_history: list[CriticRound] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
