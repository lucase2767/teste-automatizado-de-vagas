"""Orchestration: extract -> retrieve -> assess -> critic loop -> enforce -> report."""

from __future__ import annotations

import time

from pydantic import BaseModel

from .assess import Retrieved, assess_heuristic, assess_llm
from .chunking import chunk_document
from .config import Settings, load_settings
from .critic import critique_llm, enforce, verify_citations
from .embeddings import ApiEmbedder, Embedder, HashingEmbedder
from .extract import extract_requirements, extract_requirements_heuristic
from .llm import LLMClient, LLMError, build_critic, build_llm
from .observability import Tracer, TraceRecord
from .retrieval import build_retriever
from .schemas import (
    Assessment,
    CriticIssue,
    CriticRound,
    MatchReport,
    Requirement,
    RequirementKind,
    Revision,
    Status,
)
from .text import clean_query, detect_language

_WEIGHT = {RequirementKind.must: 2.0, RequirementKind.nice: 1.0}
_VALUE = {Status.met: 1.0, Status.partial: 0.5, Status.missing: 0.0}


class _Suggestions(BaseModel):
    suggestions: list[str]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embed_base_url and settings.embed_model:
        return ApiEmbedder(settings.embed_base_url, settings.embed_model, settings.llm_api_key)
    return HashingEmbedder()


def compute_score(requirements: list[Requirement], assessments: list[Assessment]) -> float:
    """Weighted coverage, 0-100. Must-haves weigh twice as much as nice-to-haves."""
    status = {a.requirement_id: a.status for a in assessments}
    total = sum(_WEIGHT[r.kind] for r in requirements)
    if total == 0:
        return 0.0
    earned = sum(_WEIGHT[r.kind] * _VALUE[status.get(r.id, Status.missing)] for r in requirements)
    return round(100 * earned / total, 1)


class Matcher:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        tracer: Tracer | None = None,
        critic: LLMClient | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.tracer = tracer or Tracer(self.settings.trace_path)
        self.llm = llm if llm is not None else build_llm(self.settings, self.tracer)
        self.embedder = embedder or build_embedder(self.settings)
        self.critic = critic if critic is not None else build_critic(self.settings, self.tracer)

    def analyze(
        self, job_text: str, cv_text: str, requirements: list[Requirement] | None = None
    ) -> MatchReport:
        """Match a CV against a posting. Pass `requirements` to skip extraction (evaluation
        uses this to compare assessors and critics on identical requirements)."""
        started = time.perf_counter()
        s = self.settings
        language = detect_language(job_text)
        warnings: list[str] = []
        llm = self.llm

        if requirements is None:
            try:
                requirements = extract_requirements(job_text, llm)
            except LLMError as exc:
                warnings.append(f"LLM unavailable, fell back to heuristic mode: {exc}")
                llm = None
                requirements = extract_requirements_heuristic(job_text)
        if not requirements:
            warnings.append("No requirements could be extracted from the job posting.")

        chunks = chunk_document("cv", cv_text, s.chunker)
        if not s.chunk_heading:
            chunks = [c.model_copy(update={"heading": ""}) for c in chunks]
        retriever = build_retriever(s.retriever, self.embedder)
        retriever.index(chunks)
        retrieved: Retrieved = {
            r.id: retriever.search(clean_query(r.text) if s.clean_query else r.text, s.top_k)
            for r in requirements
        }

        rounds = 0
        issues: list[CriticIssue] = []
        history: list[CriticRound] = []
        first_draft: dict[str, Status] = {}
        assessments: list[Assessment] | None = None
        if llm is not None and requirements:
            try:
                assessments, issues, rounds = self._generate_and_review(
                    llm, requirements, retrieved, language, warnings, history, first_draft
                )
            except LLMError as exc:
                warnings.append(f"LLM failed mid-run, fell back to heuristic mode: {exc}")
                llm, issues, rounds, history, first_draft = None, [], 0, [], {}
        if assessments is None:
            assessments = assess_heuristic(requirements, retrieved, language)

        final = enforce(requirements, assessments, retrieved, issues, language, first_draft)
        gaps = self._gaps(requirements, final)
        suggestions = self._suggestions(llm, requirements, final, language, warnings)

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        self.tracer.record(TraceRecord(kind="request", step="analyze", latency_ms=latency_ms))
        return MatchReport(
            score=compute_score(requirements, final),
            language=language,
            mode="llm" if llm is not None else "heuristic",
            requirements=requirements,
            assessments=final,
            gaps=gaps,
            suggestions=suggestions,
            critic_rounds=rounds,
            critic_model=(self.critic or llm).model if llm and s.llm_critic else None,
            unresolved_issues=[i for i in issues if i.blocking],
            removed_quotes=[i for i in issues if not i.blocking],
            critic_history=history,
            warnings=warnings,
            latency_ms=latency_ms,
        )

    def _assess_batched(
        self,
        llm: LLMClient,
        requirements: list[Requirement],
        retrieved: Retrieved,
        language: str,
        previous: list[Assessment] | None = None,
        issues: list[CriticIssue] | None = None,
    ) -> list[Assessment]:
        """Call the generator on a few requirements at a time.

        Shorter outputs are much easier for small local models: one long list of assessments
        is where they lose track and start repeating themselves.
        """
        size = self.settings.assess_batch_size
        out: list[Assessment] = []
        for i in range(0, len(requirements), size):
            batch = requirements[i : i + size]
            ids = {r.id for r in batch}
            batch_issues = [x for x in issues or [] if x.requirement_id in ids] or None
            out += assess_llm(llm, batch, retrieved, language, previous, batch_issues)
        return out

    def _generate_and_review(
        self,
        llm: LLMClient,
        requirements: list[Requirement],
        retrieved: Retrieved,
        language: str,
        warnings: list[str],
        history: list[CriticRound],
        first_draft: dict[str, Status],
    ) -> tuple[list[Assessment], list[CriticIssue], int]:
        """Generator + critic loop.

        Blocking issues send only the flagged requirements back for revision. Relevance issues
        (an unrelated quote next to good ones) are not blocking: `enforce` removes the quote.
        """
        critic = self.critic or llm
        critic_ok = self.settings.llm_critic
        assessments = self._assess_batched(llm, requirements, retrieved, language)
        first_draft.update({a.requirement_id: a.status for a in assessments})
        rounds = 0
        while True:
            issues = verify_citations(requirements, assessments, retrieved)
            reviewer = "citation-check"
            if not issues and critic_ok:
                reviewer = critic.model
                try:
                    issues = critique_llm(critic, requirements, assessments)
                except LLMError as exc:
                    # Losing the semantic review is not a reason to throw away the run: the
                    # deterministic citation check above has already passed.
                    warnings.append(f"Critic unavailable, semantic review skipped: {exc}")
                    critic_ok = False
            if issues:
                history.append(CriticRound(round=rounds, reviewer=reviewer, issues=issues))
            blocking = [i for i in issues if i.blocking]
            if not blocking or rounds >= self.settings.max_critic_rounds:
                return assessments, issues, rounds
            rounds += 1
            flagged_ids = {i.requirement_id for i in blocking}
            flagged = [r for r in requirements if r.id in flagged_ids]
            revised = self._assess_batched(llm, flagged, retrieved, language, assessments, blocking)
            merged = {a.requirement_id: a for a in assessments}
            history[-1].revisions = [
                Revision(
                    requirement_id=a.requirement_id,
                    status_before=merged[a.requirement_id].status,
                    status_after=a.status,
                    quotes_before=[e.quote for e in merged[a.requirement_id].evidence],
                    quotes_after=[e.quote for e in a.evidence],
                )
                for a in revised
                if a.requirement_id in merged
            ]
            merged.update({a.requirement_id: a for a in revised})
            assessments = list(merged.values())

    @staticmethod
    def _gaps(requirements: list[Requirement], assessments: list[Assessment]) -> list[str]:
        status = {a.requirement_id: a.status for a in assessments}
        ordered = sorted(requirements, key=lambda r: r.kind is not RequirementKind.must)
        return [
            f"[{r.kind.value}/{status[r.id].value}] {r.text}"
            for r in ordered
            if status.get(r.id, Status.missing) is not Status.met
        ]

    def _suggestions(
        self,
        llm: LLMClient | None,
        requirements: list[Requirement],
        assessments: list[Assessment],
        language: str,
        warnings: list[str],
    ) -> list[str]:
        by_id = {a.requirement_id: a for a in assessments}
        open_reqs = [r for r in requirements if by_id[r.id].status is not Status.met]
        if not open_reqs:
            return []
        if llm is not None:
            lines = "\n".join(
                f"- ({by_id[r.id].status.value}) {r.text}"
                + "".join(f' | CV: "{e.quote}"' for e in by_id[r.id].evidence)
                for r in open_reqs
            )
            language_name = "Brazilian Portuguese" if language == "pt" else "English"
            try:
                result = llm.complete_json(
                    system=(
                        "You help a candidate improve a CV for a specific job. Given the "
                        "requirements that are not fully met, write at most 5 concrete, short "
                        "suggestions. For 'partial' items, suggest how to make existing "
                        "experience more explicit or measurable. For 'missing' items, suggest "
                        "what to learn or build. Never suggest claiming experience the "
                        f"candidate does not have. Write in {language_name}."
                    ),
                    user=lines,
                    schema=_Suggestions,
                    step="suggest",
                )
                return result.suggestions[:5]
            except LLMError as exc:
                warnings.append(f"Suggestions fell back to templates: {exc}")
        template = {
            "pt": {
                Status.partial: "Deixe mais explícita e mensurável sua experiência com: {}",
                Status.missing: "Sem evidência no CV. Se você tem essa experiência, inclua; "
                "se não, é um ponto a desenvolver: {}",
            },
            "en": {
                Status.partial: "Make your experience more explicit and measurable for: {}",
                Status.missing: "No evidence in the CV. Add it if you have it; otherwise it "
                "is a gap to work on: {}",
            },
        }.get(language, {})
        return (
            [template[by_id[r.id].status].format(r.text) for r in open_reqs[:5]] if template else []
        )
