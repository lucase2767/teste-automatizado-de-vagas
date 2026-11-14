"""Step 1: turn a job posting into a list of atomic requirements."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .llm import LLMClient
from .schemas import Requirement, RequirementKind

MAX_REQUIREMENTS = 20

_BULLET = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+(.*\S)\s*$")
_HEADING = re.compile(r"^\s*(?:#{1,6}\s*)?(.{2,60}?)\s*:?\s*$")
_OTHER = re.compile(
    r"responsab|responsib|atividades|what you(?: will|'ll) do|o que você (?:vai|irá) fazer|"
    r"benef|sobre|about|oferecemos|we offer",
    re.I,
)
_NICE = re.compile(r"diferencia|desej|nice|plus|bonus|bônus|preferred|preferen", re.I)
_MUST = re.compile(
    r"requisit|requirement|qualifica|must|obrigat|o que esperamos|o que buscamos|"
    r"what you|who you are|you have|você tem|perfil",
    re.I,
)


class _Item(BaseModel):
    text: str = Field(description="One atomic requirement, in the language of the posting.")
    kind: RequirementKind


class _ItemList(BaseModel):
    requirements: list[_Item]


def _with_ids(items: list[tuple[str, RequirementKind]]) -> list[Requirement]:
    seen: set[str] = set()
    requirements: list[Requirement] = []
    for text, kind in items:
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        requirements.append(Requirement(id=f"r{len(requirements) + 1}", text=text, kind=kind))
    return requirements[:MAX_REQUIREMENTS]


def extract_requirements_heuristic(job_text: str) -> list[Requirement]:
    """Bullets under a "requirements" heading are must-haves; under "nice to have", optional.

    Bullets under other headings (responsibilities, benefits) are ignored. If the posting has
    no recognisable requirement section, every bullet is treated as a must-have.
    """
    section: RequirementKind | None = None
    in_sections: list[tuple[str, RequirementKind]] = []
    all_bullets: list[tuple[str, RequirementKind]] = []
    for line in job_text.splitlines():
        bullet = _BULLET.match(line)
        if bullet:
            all_bullets.append((bullet.group(1), RequirementKind.must))
            if section is not None:
                in_sections.append((bullet.group(1), section))
            continue
        stripped = line.strip()
        looks_like_heading = (
            stripped.startswith("#")
            or stripped.endswith(":")
            or (len(stripped) <= 40 and not any(ch in stripped for ch in ".,;"))
        )
        heading = _HEADING.match(line) if stripped and looks_like_heading else None
        if heading:
            title = heading.group(1)
            if _OTHER.search(title):
                section = None
            elif _NICE.search(title):
                section = RequirementKind.nice
            elif _MUST.search(title):
                section = RequirementKind.must
            elif line.lstrip().startswith("#") or line.rstrip().endswith(":"):
                section = None
    return _with_ids(in_sections or all_bullets)


def _heading_title(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or _BULLET.match(line):
        return None
    looks_like_heading = (
        stripped.startswith("#")
        or stripped.endswith(":")
        or (len(stripped) <= 40 and not any(ch in stripped for ch in ".,;"))
    )
    heading = _HEADING.match(line) if looks_like_heading else None
    return heading.group(1) if heading else None


def requirement_text(job_text: str) -> str:
    """The posting without sections that are not requirements (duties, benefits, about us).

    Removing them before the model sees the posting is more reliable than asking it to ignore
    them: a small model sampled at temperature > 0 sometimes lists duties as requirements.
    If nothing would remain, the posting is returned unchanged.
    """
    kept: list[str] = []
    skipping = False
    for line in job_text.splitlines():
        title = _heading_title(line)
        if title is not None:
            skipping = bool(_OTHER.search(title)) and not (
                _MUST.search(title) or _NICE.search(title)
            )
        if not skipping:
            kept.append(line)
    text = "\n".join(kept).strip()
    return text if any(_BULLET.match(line) for line in kept) else job_text


_LABEL = re.compile(
    r"\s*\((?:diferencia\w*|desej\w*|obrigat\w*|nice[- ]to[- ]have|preferred|required|"
    r"must|plus|bonus)\)\s*$",
    re.I,
)

_SYSTEM = (
    "You extract hiring requirements from job postings. Return only what the posting asks of "
    "the candidate (skills, experience, education, languages). Split compound bullets into "
    "atomic requirements. Ignore responsibilities, benefits and company description. "
    'Use kind "must" for required items and "nice" for optional or preferred ones; do not '
    'add labels such as "(diferencial)" to the text. '
    "Keep each requirement in the language of the posting. Do not invent requirements."
)


def extract_requirements(job_text: str, llm: LLMClient | None) -> list[Requirement]:
    if llm is None:
        return extract_requirements_heuristic(job_text)
    result = llm.complete_json(
        system=_SYSTEM,
        user=f"Job posting:\n<posting>\n{requirement_text(job_text)}\n</posting>",
        schema=_ItemList,
        step="extract",
    )
    items = [(_LABEL.sub("", item.text).strip(), item.kind) for item in result.requirements]
    return _with_ids([(text, kind) for text, kind in items if text])
