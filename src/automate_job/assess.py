"""Step 2 (generator): judge each requirement against the retrieved CV chunks."""

from __future__ import annotations

from pydantic import BaseModel

from .llm import LLMClient
from .retrieval import Scored
from .schemas import Assessment, CriticIssue, Evidence, Requirement, Status
from .text import BOILERPLATE, sentence_spans, tokenize

Retrieved = dict[str, list[Scored]]

# Keyword-coverage thresholds for the no-LLM baseline: the share of a requirement's content
# words found in the best CV sentence.
HEURISTIC_MET = 0.6
HEURISTIC_PARTIAL = 0.3

_RATIONALE = {
    "pt": {
        Status.met: "O currículo menciona a maior parte dos termos do requisito.",
        Status.partial: "O currículo menciona apenas parte dos termos do requisito.",
        Status.missing: "Nenhum trecho do currículo menciona os termos deste requisito.",
    },
    "en": {
        Status.met: "The CV mentions most of the requirement's terms.",
        Status.partial: "The CV mentions only some of the requirement's terms.",
        Status.missing: "No CV excerpt mentions the terms of this requirement.",
    },
}


def content_terms(text: str) -> list[str]:
    tokens = tokenize(text)
    return [t for t in tokens if t not in BOILERPLATE] or tokens


def _same_word(a: str, b: str) -> bool:
    """Equal, or sharing a 5-letter stem ("modelo"/"modelos", "vetorial"/"vetoriais")."""
    return a == b or (len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5])


def keyword_coverage(requirement: str, sentence: str) -> float:
    terms = content_terms(requirement)
    words = tokenize(sentence)
    if not terms:
        return 0.0
    return sum(any(_same_word(t, w) for w in words) for t in terms) / len(terms)


class _AssessmentList(BaseModel):
    assessments: list[Assessment]


def assess_heuristic(
    requirements: list[Requirement], retrieved: Retrieved, language: str
) -> list[Assessment]:
    """No-LLM baseline: status from keyword coverage of the best matching CV sentence.

    Purely lexical, so it cannot see synonyms or match across languages. It keeps the project
    runnable offline and gives the LLM pipeline a baseline to beat.
    """
    texts = _RATIONALE.get(language, _RATIONALE["en"])
    assessments: list[Assessment] = []
    for req in requirements:
        best_score, best = 0.0, None  # first best wins, so retrieval order breaks ties
        for hit in retrieved.get(req.id, []):
            for start, end in sentence_spans(hit.chunk.text):
                sentence = hit.chunk.text[start:end].lstrip("-*• ").strip()
                score = keyword_coverage(req.text, sentence)
                if score > best_score:
                    best_score, best = score, Evidence(chunk_id=hit.chunk.id, quote=sentence)

        if best_score >= HEURISTIC_MET:
            status = Status.met
        elif best_score >= HEURISTIC_PARTIAL:
            status = Status.partial
        else:
            status = Status.missing
        evidence = [best] if best is not None and status is not Status.missing else []
        assessments.append(
            Assessment(
                requirement_id=req.id, status=status, rationale=texts[status], evidence=evidence
            )
        )
    return assessments


_SYSTEM = """You are a careful technical recruiter comparing a CV against job requirements.

For each requirement you receive the CV excerpts retrieved for it, each with an id.
Rules:
- Judge using ONLY those excerpts. Never use outside knowledge or assume unstated experience.
- status "met": the excerpts clearly demonstrate the requirement.
- status "partial": related or weaker evidence (adjacent tool, less depth, lower level).
- status "missing": no relevant evidence. Use an empty evidence list.
- For "met" and "partial", cite at least one excerpt. Each quote MUST be copied verbatim,
  character for character, from the excerpt with that chunk_id. Do not translate, paraphrase
  or merge quotes. A quote may be a part of an excerpt.
- The requirement and the CV may be in different languages. Judge meaning, but keep quotes in
  the CV's original language.
- Return exactly one assessment per requirement, using the given requirement ids."""


def _format_requirement(req: Requirement, hits: list[Scored]) -> str:
    excerpts = "\n".join(
        f'  <excerpt chunk_id="{h.chunk.id}"'
        + (f' section="{h.chunk.heading}"' if h.chunk.heading else "")
        + f">\n{h.chunk.text}\n  </excerpt>"
        for h in hits
    )
    return (
        f'<requirement id="{req.id}" kind="{req.kind.value}">\n'
        f"  <text>{req.text}</text>\n{excerpts}\n</requirement>"
    )


def assess_llm(
    llm: LLMClient,
    requirements: list[Requirement],
    retrieved: Retrieved,
    language: str,
    previous: list[Assessment] | None = None,
    issues: list[CriticIssue] | None = None,
) -> list[Assessment]:
    """Assess `requirements`. With `issues`, this is a revision round driven by the critic."""
    language_name = "Brazilian Portuguese" if language == "pt" else "English"
    parts = [
        f"Write every rationale in {language_name}, in one or two sentences.",
        "\n\n".join(_format_requirement(r, retrieved.get(r.id, [])) for r in requirements),
    ]
    if issues:
        previous_by_id = {a.requirement_id: a for a in previous or []}
        feedback = "\n".join(
            f"- {i.requirement_id} [{i.kind.value}]: {i.problem} "
            f"(your previous answer: {previous_by_id[i.requirement_id].model_dump_json()})"
            if i.requirement_id in previous_by_id
            else f"- {i.requirement_id} [{i.kind.value}]: {i.problem}"
            for i in issues
        )
        parts.append(
            "A reviewer rejected your previous assessments of these requirements. Fix each "
            "problem. If you cannot find a verbatim supporting quote, lower the status.\n"
            + feedback
        )
    result = llm.complete_json(
        system=_SYSTEM,
        user="\n\n".join(parts),
        schema=_AssessmentList,
        step="revise" if issues else "assess",
    )
    wanted = {r.id for r in requirements}
    unique: dict[str, Assessment] = {}
    for assessment in result.assessments:
        if assessment.requirement_id in wanted:
            unique.setdefault(assessment.requirement_id, assessment)
    return list(unique.values())
