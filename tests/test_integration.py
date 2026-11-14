"""Full pipeline through the real HTTP client, against a scripted OpenAI-compatible server."""

import json

import httpx

from automate_job.chunking import chunk_document
from automate_job.config import Settings
from automate_job.llm import OpenAICompatClient
from automate_job.observability import Tracer
from automate_job.pipeline import Matcher
from automate_job.schemas import Status

QUOTE = "busca vetorial no Qdrant"


def test_pipeline_over_http_with_a_revision_round(job_pt, cv_pt):
    chunk = next(c for c in chunk_document("cv", cv_pt, Settings().chunker) if QUOTE in c.text)
    replies = [
        {"requirements": [{"text": "Conhecimento em bancos de dados vetoriais", "kind": "must"}]},
        {  # the model "translates" the quote instead of copying it
            "assessments": [
                {
                    "requirement_id": "r1",
                    "status": "met",
                    "rationale": "Usou Qdrant.",
                    "evidence": [{"chunk_id": chunk.id, "quote": "vector search with Qdrant"}],
                }
            ]
        },
        {
            "assessments": [
                {
                    "requirement_id": "r1",
                    "status": "met",
                    "rationale": "Usou Qdrant em um projeto.",
                    "evidence": [{"chunk_id": chunk.id, "quote": QUOTE}],
                }
            ]
        },
        {"verdicts": [{"requirement_id": "r1", "supported": True}]},
    ]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"][-1]["content"])
        body = {
            "choices": [{"message": {"content": json.dumps(replies.pop(0))}}],
            "usage": {"prompt_tokens": 800, "completion_tokens": 100},
        }
        return httpx.Response(200, json=body)

    tracer = Tracer()
    llm = OpenAICompatClient(
        "http://llm.test/v1",
        "m",
        tracer=tracer,
        price_in_per_mtok=0.5,
        price_out_per_mtok=1.5,
        transport=httpx.MockTransport(handler),
    )
    report = Matcher(Settings(top_k=50), llm=llm, tracer=tracer).analyze(job_pt, cv_pt)

    assert replies == []
    assert report.mode == "llm" and report.critic_rounds == 1 and report.score == 100.0
    assert report.assessments[0].status is Status.met
    assert report.assessments[0].evidence[0].quote == QUOTE
    assert report.suggestions == [] and report.warnings == []
    assert chunk.text in seen[1]  # the generator saw the retrieved excerpt
    assert "does not appear verbatim" in seen[2]  # the critic's reason reached the revision

    summary = tracer.summary()
    assert summary["requests"] == 1 and summary["llm_calls"] == 4
    assert list(summary["by_step"]) == ["extract", "assess", "revise", "critic"]
    assert summary["cost_usd"] == round(4 * (800 * 0.5 + 100 * 1.5) / 1e6, 6)
