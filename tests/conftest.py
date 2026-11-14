from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from automate_job.llm import LLMError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class FakeLLM:
    """Scripted LLM: replies are queued per pipeline step and validated like real ones."""

    model = "fake"

    def __init__(self, replies: dict[str, list[dict]], fail_on: str | None = None) -> None:
        self.replies = {step: list(queue) for step, queue in replies.items()}
        self.fail_on = fail_on
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, *, system: str, user: str, schema: type[BaseModel], step: str):
        self.calls.append((step, user))
        if step == self.fail_on:
            raise LLMError(f"simulated failure at {step}")
        queue = self.replies.get(step)
        if not queue:
            raise AssertionError(f"FakeLLM has no reply left for step {step!r}")
        return schema.model_validate(queue.pop(0))

    @property
    def steps(self) -> list[str]:
        return [step for step, _ in self.calls]


@pytest.fixture
def cv_pt() -> str:
    return (DATA / "eval" / "cvs" / "cv_pt_suporte.md").read_text(encoding="utf-8")


@pytest.fixture
def job_pt() -> str:
    return (DATA / "samples" / "job_ai_engineer_pt.md").read_text(encoding="utf-8")
