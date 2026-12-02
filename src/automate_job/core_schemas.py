"""Pydantic models of the core (nucleo) API. They mirror openapi/nucleo.yaml, which is the
source of truth; tests/test_core_api.py checks every response against that file."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter

from .schemas import MatchReport

CONTRACT_VERSION = "1"
MAX_TEXT = 30_000

_HTTP_URL = TypeAdapter(HttpUrl)


def _check_url(value: str) -> str:
    """Validate as an http(s) URL but keep the original string: HttpUrl would normalize it
    (for example, add a trailing slash), and the GUI should show the link as published."""
    _HTTP_URL.validate_python(value)
    return value


Url = Annotated[str, AfterValidator(_check_url)]


class Modality(StrEnum):
    remote = "remote"
    hybrid = "hybrid"
    onsite = "onsite"
    unknown = "unknown"


class Contract(StrEnum):
    clt = "clt"
    pj = "pj"
    other = "other"
    unknown = "unknown"


class DeliveryState(StrEnum):
    queued = "queued"
    evaluating = "evaluating"
    evaluated = "evaluated"
    failed = "failed"
    stored = "stored"
    unknown = "unknown"


class Error(BaseModel):
    error: str
    detail: Any = None


class JobKey(BaseModel):
    source: str
    external_id: str

    def as_tuple(self) -> tuple[str, str]:
        return (self.source, self.external_id)


class Salary(BaseModel):
    min: float | None = None
    max: float | None = None
    currency: str | None = None
    period: Literal["hour", "month", "year"] | None = None


class Job(BaseModel):
    source: str
    external_id: str
    title: str = Field(min_length=1)
    company: str | None = None
    location: str | None = None
    url: Url
    modality: Modality = Modality.unknown
    contract: Contract = Contract.unknown
    seniority: str | None = None
    salary: Salary | None = None
    date_posted: date | None = None
    technologies: list[str] = Field(default_factory=list)
    description: str = Field(min_length=20, max_length=MAX_TEXT)
    fetched_at: datetime

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.external_id)


class IngestBatch(BaseModel):
    contract_version: str
    jobs: list[Job] = Field(min_length=1, max_length=100)


class IngestAccepted(BaseModel):
    accepted: int
    duplicates: int


class KeysRequest(BaseModel):
    keys: list[JobKey] = Field(max_length=500)


class KeyState(BaseModel):
    key: JobKey
    state: DeliveryState


class KeyStates(BaseModel):
    items: list[KeyState]


class CvInput(BaseModel):
    filename: str
    text: str = Field(min_length=20, max_length=MAX_TEXT)


class CvAccepted(BaseModel):
    cv_id: str


class LlmEndpoint(BaseModel):
    # Keys stay in memory only: repr=False keeps them out of reprs, and hide_input_in_errors
    # keeps them out of validation error messages.
    model_config = ConfigDict(hide_input_in_errors=True)

    provider: Literal["openai_compatible", "anthropic"]
    base_url: Url | None = None
    model: str = Field(min_length=1)
    api_key: str = Field(min_length=1, repr=False)


class LlmConfig(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    main: LlmEndpoint
    critic: LlmEndpoint | None = None


class LlmSummary(BaseModel):
    provider: str
    model: str


class LlmStatus(BaseModel):
    main: LlmSummary | None
    critic: LlmSummary | None


class QueueCounts(BaseModel):
    queued: int = 0
    evaluating: int = 0
    evaluated: int = 0
    failed: int = 0


class CoreStatus(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    contract_version: str = CONTRACT_VERSION
    cv_id: str | None
    llm: LlmStatus
    queue: QueueCounts


class Evaluation(BaseModel):
    result_id: str
    job: Job
    cv_id: str
    evaluated_at: datetime
    report: MatchReport


class ResultsPage(BaseModel):
    items: list[Evaluation]
    next_cursor: str | None


class AckRequest(BaseModel):
    result_ids: list[str] = Field(min_length=1, max_length=500)
