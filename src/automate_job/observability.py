"""Minimal tracing: one record per LLM call and per analysed request.

Records are kept in memory for `/stats` and optionally appended to a JSONL file. The record
shape (step, model, latency, tokens, cost) maps directly onto Langfuse or OpenTelemetry spans
when the project outgrows a log file.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TraceRecord:
    kind: str  # "llm" or "request"
    step: str
    latency_ms: float
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    ok: bool = True
    ts: float = field(default_factory=time.time)


class Tracer:
    def __init__(self, path: str | None = None) -> None:
        self._path = Path(path) if path else None
        self._records: list[TraceRecord] = []
        self._lock = threading.Lock()

    def record(self, record: TraceRecord) -> None:
        with self._lock:
            self._records.append(record)
            if self._path:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    @property
    def records(self) -> list[TraceRecord]:
        with self._lock:
            return list(self._records)

    def summary(self) -> dict:
        records = self.records
        llm = [r for r in records if r.kind == "llm"]
        requests = [r for r in records if r.kind == "request"]

        def avg(values: list[float]) -> float:
            return round(sum(values) / len(values), 2) if values else 0.0

        by_step: dict[str, dict] = {}
        for r in llm:
            step = by_step.setdefault(r.step, {"calls": 0, "tokens": 0, "cost_usd": 0.0})
            step["calls"] += 1
            step["tokens"] += r.prompt_tokens + r.completion_tokens
            step["cost_usd"] = round(step["cost_usd"] + r.cost_usd, 6)
        return {
            "requests": len(requests),
            "avg_request_latency_ms": avg([r.latency_ms for r in requests]),
            "llm_calls": len(llm),
            "llm_errors": sum(not r.ok for r in llm),
            "avg_llm_latency_ms": avg([r.latency_ms for r in llm]),
            "prompt_tokens": sum(r.prompt_tokens for r in llm),
            "completion_tokens": sum(r.completion_tokens for r in llm),
            "cost_usd": round(sum(r.cost_usd for r in llm), 6),
            "by_step": by_step,
        }
