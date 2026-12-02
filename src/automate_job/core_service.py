"""In-memory state of the core (nucleo): current CV, LLM configuration and the evaluation queue.

The core has no database. A posting that the GUI has not acknowledged is lost if the process
stops, and that is by design: the feeder keeps every posting in MongoDB until
`/v1/ingest/status` reports it as `stored`, and sends anything else again.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .config import Settings
from .core_schemas import (
    CONTRACT_VERSION,
    CoreStatus,
    CvAccepted,
    CvInput,
    DeliveryState,
    Evaluation,
    IngestAccepted,
    IngestBatch,
    Job,
    JobKey,
    KeyState,
    KeyStates,
    LlmConfig,
    LlmStatus,
    LlmSummary,
    QueueCounts,
    ResultsPage,
)
from .pipeline import Matcher
from .schemas import MatchReport

OPENAI_DEFAULT_URL = "https://api.openai.com/v1"

MatcherFactory = Callable[[LlmConfig], Matcher]


class ServiceError(Exception):
    """An error the API turns into an HTTP response with the contract's Error body."""

    def __init__(self, status: int, error: str, detail: object = None) -> None:
        super().__init__(error)
        self.status = status
        self.error = error
        self.detail = detail


def default_matcher_factory(config: LlmConfig) -> Matcher:
    """Build a Matcher for an OpenAI-compatible main model and an optional critic."""
    main, critic = config.main, config.critic
    for endpoint in (main, critic):
        if endpoint is not None and endpoint.provider != "openai_compatible":
            raise ServiceError(422, "validation", "The Anthropic provider is not implemented yet.")
    settings = Settings(
        llm_base_url=main.base_url or OPENAI_DEFAULT_URL,
        llm_api_key=main.api_key,
        llm_model=main.model,
        critic_base_url=(critic.base_url or OPENAI_DEFAULT_URL) if critic else None,
        critic_api_key=critic.api_key if critic else "",
        critic_model=critic.model if critic else "",
    )
    return Matcher(settings)


@dataclass
class _Entry:
    job: Job
    state: DeliveryState
    seq: int = 0  # evaluation order, set when evaluated
    result_id: str | None = None
    cv_id: str | None = None
    evaluated_at: datetime | None = None
    report: MatchReport | None = None
    error: str | None = None


@dataclass
class _Cv:
    cv_id: str
    text: str


@dataclass
class CoreService:
    matcher_factory: MatcherFactory = default_matcher_factory
    version: str = "0"
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _wake: threading.Event = field(default_factory=threading.Event, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _worker: threading.Thread | None = field(default=None, repr=False)
    _cv: _Cv | None = field(default=None, repr=False)
    _llm: LlmConfig | None = field(default=None, repr=False)
    _matcher: Matcher | None = field(default=None, repr=False)
    _entries: dict[tuple[str, str], _Entry] = field(default_factory=dict, repr=False)
    _queue: list[tuple[str, str]] = field(default_factory=list, repr=False)
    _by_result: dict[str, tuple[str, str]] = field(default_factory=dict, repr=False)
    _seq: int = 0

    # --- configuration -------------------------------------------------------------------

    def set_cv(self, cv: CvInput) -> CvAccepted:
        cv_id = hashlib.sha256(cv.text.encode("utf-8")).hexdigest()
        with self._lock:
            self._cv = _Cv(cv_id=cv_id, text=cv.text)
        self._wake.set()
        return CvAccepted(cv_id=cv_id)

    def set_llm(self, config: LlmConfig) -> None:
        matcher = self.matcher_factory(config)  # raises ServiceError before changing state
        with self._lock:
            self._llm = config
            self._matcher = matcher
        self._wake.set()

    def status(self) -> CoreStatus:
        with self._lock:
            counts = QueueCounts()
            for entry in self._entries.values():
                if entry.state in (
                    DeliveryState.queued,
                    DeliveryState.evaluating,
                    DeliveryState.evaluated,
                    DeliveryState.failed,
                ):
                    setattr(counts, entry.state.value, getattr(counts, entry.state.value) + 1)
            llm = self._llm
            return CoreStatus(
                version=self.version,
                cv_id=self._cv.cv_id if self._cv else None,
                llm=LlmStatus(
                    main=LlmSummary(provider=llm.main.provider, model=llm.main.model)
                    if llm
                    else None,
                    critic=LlmSummary(provider=llm.critic.provider, model=llm.critic.model)
                    if llm and llm.critic
                    else None,
                ),
                queue=counts,
            )

    # --- feeder side ---------------------------------------------------------------------

    def ingest(self, batch: IngestBatch) -> IngestAccepted:
        major = batch.contract_version.split(".", 1)[0].strip()
        if major != CONTRACT_VERSION:
            raise ServiceError(
                409,
                "unsupported_contract_version",
                f"Supported major version: {CONTRACT_VERSION}; got {batch.contract_version!r}.",
            )
        accepted = duplicates = 0
        with self._lock:
            if self._cv is None or self._matcher is None:
                missing = [n for n, v in (("cv", self._cv), ("llm", self._matcher)) if v is None]
                raise ServiceError(503, "not_ready", {"missing": missing})
            seen: set[tuple[str, str]] = set()
            for job in batch.jobs:
                key = job.key
                entry = self._entries.get(key)
                if key in seen or (entry is not None and entry.state != DeliveryState.failed):
                    duplicates += 1
                    continue
                seen.add(key)
                if entry is not None and entry.result_id:
                    self._by_result.pop(entry.result_id, None)
                self._entries[key] = _Entry(job=job, state=DeliveryState.queued)
                self._queue.append(key)
                accepted += 1
        if accepted:
            self._wake.set()
        return IngestAccepted(accepted=accepted, duplicates=duplicates)

    def key_states(self, keys: list[JobKey]) -> KeyStates:
        with self._lock:
            items = []
            for key in keys:
                entry = self._entries.get(key.as_tuple())
                items.append(
                    KeyState(key=key, state=entry.state if entry else DeliveryState.unknown)
                )
        return KeyStates(items=items)

    # --- evaluation ----------------------------------------------------------------------

    def process_pending(self) -> int:
        """Evaluate every queued posting, one at a time, in arrival order. Returns how many
        were processed. The lock is released while a posting is evaluated, so the API stays
        responsive during long LLM calls."""
        done = 0
        while True:
            with self._lock:
                if not self._queue or self._cv is None or self._matcher is None:
                    return done
                key = self._queue.pop(0)
                entry = self._entries[key]
                entry.state = DeliveryState.evaluating
                cv, matcher = self._cv, self._matcher
            try:
                report = matcher.analyze(entry.job.description, cv.text)
            except Exception as exc:  # noqa: BLE001 - any failure marks the posting failed
                with self._lock:
                    entry.state = DeliveryState.failed
                    entry.error = f"{type(exc).__name__}: {exc}"
            else:
                with self._lock:
                    self._seq += 1
                    entry.seq = self._seq
                    entry.result_id = uuid.uuid4().hex
                    entry.cv_id = cv.cv_id
                    entry.evaluated_at = datetime.now(UTC)
                    entry.report = report
                    entry.state = DeliveryState.evaluated
                    self._by_result[entry.result_id] = key
            done += 1

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, name="core-worker", daemon=True)
        self._worker.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker:
            self._worker.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if not self._stop.is_set():
                self.process_pending()

    # --- GUI side ------------------------------------------------------------------------

    def results(self, since: str | None, limit: int) -> ResultsPage:
        after = _decode_cursor(since) if since else 0
        with self._lock:
            ready = sorted(
                (
                    e
                    for e in self._entries.values()
                    if e.state == DeliveryState.evaluated and e.seq > after
                ),
                key=lambda e: e.seq,
            )
            page = ready[:limit]
            items = [
                Evaluation(
                    result_id=e.result_id,
                    job=e.job,
                    cv_id=e.cv_id,
                    evaluated_at=e.evaluated_at,
                    report=e.report,
                )
                for e in page
            ]
            more = len(ready) > limit
        return ResultsPage(items=items, next_cursor=_encode_cursor(page[-1].seq) if more else None)

    def ack(self, result_ids: list[str]) -> None:
        with self._lock:
            for result_id in result_ids:
                key = self._by_result.get(result_id)
                if key is None:
                    continue
                entry = self._entries[key]
                if entry.state == DeliveryState.evaluated:
                    entry.state = DeliveryState.stored


def _encode_cursor(seq: int) -> str:
    return base64.urlsafe_b64encode(f"seq:{seq}".encode()).decode().rstrip("=")


def _decode_cursor(cursor: str) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
        prefix, _, number = raw.partition(":")
        if prefix != "seq":
            raise ValueError(raw)
        return int(number)
    except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
        raise ServiceError(422, "validation", "Invalid cursor.") from exc
