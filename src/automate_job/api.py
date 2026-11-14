"""HTTP API. Run with: uvicorn automate_job.api:app --reload"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .ingest import IngestError, extract_text
from .pipeline import Matcher
from .schemas import MatchReport

MAX_CHARS = 30_000

app = FastAPI(
    title="automate_job",
    version=__version__,
    description="Match a CV against a job posting with RAG and a generator + critic loop.",
)


@lru_cache(maxsize=1)
def get_matcher() -> Matcher:
    return Matcher()


MatcherDep = Annotated[Matcher, Depends(get_matcher)]


class AnalyzeRequest(BaseModel):
    job_text: str = Field(min_length=20, max_length=MAX_CHARS)
    cv_text: str = Field(min_length=20, max_length=MAX_CHARS)


@app.get("/health")
def health(matcher: MatcherDep) -> dict:
    s = matcher.settings
    return {
        "status": "ok",
        "version": __version__,
        "mode": "llm" if matcher.llm is not None else "heuristic",
        "llm_model": s.llm_model or None,
        "critic_model": matcher.critic.model if matcher.critic else None,
        "embedder": matcher.embedder.name,
        "chunker": s.chunker,
        "retriever": s.retriever,
    }


@app.post("/analyze")
def analyze(request: AnalyzeRequest, matcher: MatcherDep) -> MatchReport:
    return matcher.analyze(request.job_text, request.cv_text)


@app.post("/analyze/upload")
async def analyze_upload(
    matcher: MatcherDep,
    job_text: Annotated[str, Form(min_length=20, max_length=MAX_CHARS)],
    cv_file: Annotated[UploadFile, File(description="CV as .pdf, .txt or .md")],
) -> MatchReport:
    try:
        cv_text = extract_text(cv_file.filename or "cv.txt", await cv_file.read())
    except IngestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if len(cv_text.strip()) < 20:
        raise HTTPException(status_code=422, detail="The CV has too little text.")
    return matcher.analyze(job_text, cv_text[:MAX_CHARS])


@app.get("/stats")
def stats(matcher: MatcherDep) -> dict:
    """Latency, token and cost totals since the process started."""
    return matcher.tracer.summary()
