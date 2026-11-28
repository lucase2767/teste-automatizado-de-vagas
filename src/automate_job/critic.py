"""Step 3 (critic): check the generator's work before anything reaches the user.

Two layers:
1. `verify_citations` is deterministic. Every quote must exist verbatim in a chunk that was
   actually retrieved for that requirement. This catches fabricated evidence with certainty
   and costs nothing.
2. `critique_llm` is a second model pass that asks whether a real quote actually supports the
   claimed status.

`enforce` is the fail-closed end of the loop: whatever is still unverified after the allowed
revision rounds is removed or downgraded, never shown as if it were fine.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .assess import Retrieved
from .llm import LLMClient
from .schemas import Assessment, CriticIssue, Evidence, IssueKind, Requirement, Status
from .text import squash


def _quote_is_valid(evidence: Evidence, chunk_texts: dict[str, str]) -> str | None:
    """Return a problem description, or None when the quote checks out."""
    chunk_text = chunk_texts.get(evidence.chunk_id)
    if chunk_text is None:
        return f"chunk_id {evidence.chunk_id!r} was not among the retrieved excerpts."
    quote = squash(evidence.quote.strip(" \"'“”…."))
    if len(quote) < 8:
        return f"quote {evidence.quote!r} is too short to count as evidence."
    if quote not in squash(chunk_text):
        return f"quote {evidence.quote!r} does not appear verbatim in {evidence.chunk_id}."
    return None


def verify_citations(
    requirements: list[Requirement], assessments: list[Assessment], retrieved: Retrieved
) -> list[CriticIssue]:
    by_id = {a.requirement_id: a for a in assessments}
    issues: list[CriticIssue] = []
    for req in requirements:
        assessment = by_id.get(req.id)
        if assessment is None:
            issues.append(
                CriticIssue(
                    requirement_id=req.id,
                    kind=IssueKind.coverage,
                    problem="No assessment was returned for this requirement.",
                )
            )
            continue
        chunk_texts = {hit.chunk.id: hit.chunk.text for hit in retrieved.get(req.id, [])}
        for evidence in assessment.evidence:
            problem = _quote_is_valid(evidence, chunk_texts)
            if problem:
                issues.append(
                    CriticIssue(requirement_id=req.id, kind=IssueKind.citation, problem=problem)
                )
        if assessment.status is not Status.missing and not assessment.evidence:
            issues.append(
                CriticIssue(
                    requirement_id=req.id,
                    kind=IssueKind.citation,
                    problem=f"Status {assessment.status.value!r} needs at least one quote.",
                )
            )
    return issues


class _Verdict(BaseModel):
    requirement_id: str
    supported: bool = Field(description="Whether the relevant quotes justify the claimed status.")
    irrelevant_quotes: list[int] = Field(
        default_factory=list,
        description="Numbers (n) of quotes that are unrelated to the requirement.",
    )
    problem: str = ""


class _VerdictList(BaseModel):
    verdicts: list[_Verdict]


_SYSTEM = """You are a strict reviewer of CV assessments written by another model.

For each item you get a job requirement, the status the other model assigned, and the numbered
CV quotes it cited.
1. List in irrelevant_quotes the number of every quote that is unrelated to the requirement
   (for example a course name cited for "experience with X", or a sentence about a different
   skill). Keep quotes that are relevant, even if weak.
2. Using only the relevant quotes, decide whether they justify the status:
   - "met" needs quotes that clearly demonstrate the requirement.
   - "partial" needs quotes that are genuinely related to it.
   Set supported=false when they are too weak for the claimed status, and say why in one
   sentence.
Do not reward plausible guesses: only the quoted text counts."""


def critique_llm(
    llm: LLMClient, requirements: list[Requirement], assessments: list[Assessment]
) -> list[CriticIssue]:
    req_by_id = {r.id: r for r in requirements}
    items = [
        f'<item requirement_id="{a.requirement_id}" status="{a.status.value}">\n'
        f"  <requirement>{req_by_id[a.requirement_id].text}</requirement>\n"
        + "\n".join(f'  <quote n="{n}">{e.quote}</quote>' for n, e in enumerate(a.evidence, 1))
        + "\n</item>"
        for a in assessments
        if a.status is not Status.missing and a.requirement_id in req_by_id
    ]
    if not items:
        return []
    result = llm.complete_json(
        system=_SYSTEM, user="\n\n".join(items), schema=_VerdictList, step="critic"
    )
    evidence_by_id = {a.requirement_id: a.evidence for a in assessments}
    issues: list[CriticIssue] = []
    for v in result.verdicts:
        if v.requirement_id not in req_by_id:
            continue
        evidence = evidence_by_id.get(v.requirement_id, [])
        for n in sorted(set(v.irrelevant_quotes)):
            if 1 <= n <= len(evidence):
                issues.append(
                    CriticIssue(
                        requirement_id=v.requirement_id,
                        kind=IssueKind.relevance,
                        problem="Quote is unrelated to the requirement.",
                        quote=evidence[n - 1].quote,
                    )
                )
        if not v.supported:
            issues.append(
                CriticIssue(
                    requirement_id=v.requirement_id,
                    kind=IssueKind.support,
                    problem=v.problem or "The quotes do not support the claimed status.",
                )
            )
    return issues


_RANK = {Status.missing: 0, Status.partial: 1, Status.met: 2}
_DOWNGRADE = {Status.met: Status.partial, Status.partial: Status.missing}
_NOTE = {
    "pt": " [Rebaixado pela verificação automática: evidência não confirmada.]",
    "en": " [Downgraded by automatic verification: evidence could not be confirmed.]",
}


def enforce(
    requirements: list[Requirement],
    assessments: list[Assessment],
    retrieved: Retrieved,
    issues: list[CriticIssue],
    language: str,
    first_draft: dict[str, Status] | None = None,
) -> list[Assessment]:
    """Fail closed: return assessments in which every remaining claim has verified evidence.

    A requirement the critic still rejects is downgraded one level, but never below one level
    under the generator's first draft: when a revision has already lowered the status, the
    complaint has been acted on and is not punished a second time.
    """
    note = _NOTE.get(language, _NOTE["en"])
    by_id = {a.requirement_id: a for a in assessments}
    support_flagged = {i.requirement_id for i in issues if i.kind is IssueKind.support}
    irrelevant = {(i.requirement_id, i.quote) for i in issues if i.kind is IssueKind.relevance}
    final: list[Assessment] = []
    for req in requirements:
        assessment = by_id.get(req.id)
        if assessment is None:
            final.append(
                Assessment(requirement_id=req.id, status=Status.missing, rationale=note.strip())
            )
            continue
        chunk_texts = {hit.chunk.id: hit.chunk.text for hit in retrieved.get(req.id, [])}
        valid = [
            Evidence(chunk_id=e.chunk_id, quote=e.quote.strip().lstrip("-*• ").strip())
            for e in assessment.evidence
            if _quote_is_valid(e, chunk_texts) is None and (req.id, e.quote) not in irrelevant
        ]
        status, rationale = assessment.status, assessment.rationale
        if status is not Status.missing and not valid:
            status, rationale = Status.missing, rationale + note
        elif req.id in support_flagged and status is not Status.missing:
            draft = (first_draft or {}).get(req.id, status)
            if _RANK[status] >= _RANK[draft]:  # not lowered by a revision yet
                status, rationale = _DOWNGRADE[status], rationale + note
        if status is Status.missing:
            valid = []
        final.append(
            Assessment(requirement_id=req.id, status=status, rationale=rationale, evidence=valid)
        )
    return final
