"""Core (nucleo) API: behaviour and conformance to openapi/nucleo.yaml.

Every JSON response produced here is validated against the schema the contract declares for
that path, method and status code (see ContractClient). No network, no real LLM: evaluation
runs synchronously through CoreService.process_pending().
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from openapi_schema_validator import OAS31Validator
from openapi_spec_validator import validate as validate_spec
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from automate_job.config import Settings
from automate_job.core_api import create_app
from automate_job.core_schemas import LlmConfig
from automate_job.core_service import CoreService
from automate_job.pipeline import Matcher

ROOT = Path(__file__).resolve().parents[1]

SPEC_PATH = ROOT / "openapi" / "nucleo.yaml"
SPEC = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
REGISTRY = Registry().with_resource(
    "urn:nucleo", Resource.from_contents(SPEC, default_specification=DRAFT202012)
)
TOKEN = "test-token-0123456789"
SECRET_KEY = "sk-SECRET-must-never-leak-42"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

LLM_CONFIG = {
    "main": {
        "provider": "openai_compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "some/model",
        "api_key": SECRET_KEY,
    },
    "critic": {"provider": "openai_compatible", "model": "critic/model", "api_key": SECRET_KEY},
}


def _operation(method: str, path: str) -> dict:
    return SPEC["paths"][path][method.lower()]


def _response_schema(method: str, path: str, status: int) -> dict | None:
    """Schema the contract declares for this response, or None when it has no body."""
    responses = _operation(method, path)["responses"]
    assert str(status) in responses, f"{method} {path} -> {status} is not in the contract"
    response = responses[str(status)]
    if "$ref" in response:
        name = response["$ref"].split("/")[-1]
        response = SPEC["components"]["responses"][name]
    content = response.get("content")
    if not content:
        return None
    return content["application/json"]["schema"]


def _rewrite_refs(node):
    """Point the contract's local refs (#/components/...) at the registry resource."""
    if isinstance(node, dict):
        return {
            k: ("urn:nucleo" + v if k == "$ref" and v.startswith("#") else _rewrite_refs(v))
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_rewrite_refs(v) for v in node]
    return node


class ContractClient:
    """TestClient wrapper that checks each response against the contract and keeps the raw
    bodies, so tests can also search them for leaked secrets."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.bodies: list[str] = []
        self.checked = 0

    def request(self, method: str, path: str, *, auth: bool = True, **kwargs):
        headers = {**(AUTH if auth else {}), **kwargs.pop("headers", {})}
        response = self.client.request(method, path, headers=headers, **kwargs)
        self.bodies.append(response.text)
        schema = _response_schema(method, path, response.status_code)
        if schema is None:
            assert response.content == b"", f"{method} {path}: unexpected body"
        else:
            errors = list(
                OAS31Validator(_rewrite_refs(schema), registry=REGISTRY).iter_errors(
                    response.json()
                )
            )
            assert not errors, f"{method} {path} {response.status_code}: {errors[0].message}"
        self.checked += 1
        return response

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def put(self, path: str, **kw):
        return self.request("PUT", path, **kw)

    def post(self, path: str, **kw):
        return self.request("POST", path, **kw)


def heuristic_factory(_: LlmConfig) -> Matcher:
    return Matcher(Settings())  # no base URL: heuristic mode, no network


def make(factory=heuristic_factory):
    service = CoreService(matcher_factory=factory, version="test")
    app = create_app(TOKEN, service, worker=False)
    return ContractClient(TestClient(app)), service


@pytest.fixture
def api():
    return make()


def job(external_id: str, description: str, title: str = "AI Engineer") -> dict:
    return {
        "source": "jobspipe",
        "external_id": external_id,
        "title": title,
        "company": "Acme",
        "location": "Remote",
        "url": f"https://example.com/jobs/{external_id}",
        "modality": "remote",
        "contract": "pj",
        "technologies": ["python"],
        "description": description,
        "fetched_at": datetime(2026, 12, 2, 12, 0, tzinfo=UTC).isoformat(),
    }


def batch(*jobs: dict, version: str = "1") -> dict:
    return {"contract_version": version, "jobs": list(jobs)}


def ready(client: ContractClient, cv_text: str) -> str:
    cv = client.put("/v1/cv", json={"filename": "cv.md", "text": cv_text})
    assert cv.status_code == 200
    assert client.put("/v1/llm-config", json=LLM_CONFIG).status_code == 204
    return cv.json()["cv_id"]


def key(external_id: str) -> dict:
    return {"source": "jobspipe", "external_id": external_id}


# --- contract shape ---------------------------------------------------------------------


def test_contract_file_is_valid_openapi():
    validate_spec(SPEC)


def test_app_routes_match_the_contract_exactly(api):
    client, _ = api
    routes = {
        (method, route.path)
        for route in client.client.app.routes
        if route.path.startswith("/v1")
        for method in route.methods
    }
    contract = {(m.upper(), p) for p, ops in SPEC["paths"].items() for m in ops}
    assert routes == contract


# --- auth -------------------------------------------------------------------------------

CALLS = [
    ("GET", "/v1/status", None),
    ("PUT", "/v1/cv", {"filename": "a", "text": "x" * 30}),
    ("PUT", "/v1/llm-config", LLM_CONFIG),
    ("POST", "/v1/ingest", {"contract_version": "1", "jobs": []}),
    ("POST", "/v1/ingest/status", {"keys": []}),
    ("GET", "/v1/results", None),
    ("POST", "/v1/results/ack", {"result_ids": ["x"]}),
]


@pytest.mark.parametrize(("method", "path", "body"), CALLS)
def test_every_route_requires_the_token(api, method, path, body):
    client, _ = api
    missing = client.request(method, path, auth=False, json=body)
    wrong = client.request(
        method, path, auth=False, json=body, headers={"Authorization": "Bearer nope"}
    )
    assert missing.status_code == wrong.status_code == 401
    assert wrong.json()["error"] == "unauthorized"


def test_create_app_refuses_an_empty_token():
    with pytest.raises(ValueError):
        create_app("")


# --- readiness and versioning -----------------------------------------------------------


def test_ingest_before_cv_or_llm_returns_503(api, job_pt, cv_pt):
    client, _ = api
    first = client.post("/v1/ingest", json=batch(job("1", job_pt)))
    assert first.status_code == 503
    assert set(first.json()["detail"]["missing"]) == {"cv", "llm"}
    client.put("/v1/cv", json={"filename": "cv.md", "text": cv_pt})
    second = client.post("/v1/ingest", json=batch(job("1", job_pt)))
    assert second.status_code == 503 and second.json()["detail"]["missing"] == ["llm"]


def test_unknown_contract_major_is_rejected(api, job_pt, cv_pt):
    client, _ = api
    ready(client, cv_pt)
    assert client.post("/v1/ingest", json=batch(job("1", job_pt), version="2")).status_code == 409
    assert client.post("/v1/ingest", json=batch(job("1", job_pt), version="1.3")).status_code == 202


def test_invalid_job_is_a_contract_shaped_422(api, cv_pt):
    client, _ = api
    ready(client, cv_pt)
    bad = job("1", "too short")
    bad["url"] = "not a url"
    response = client.post("/v1/ingest", json=batch(bad))
    assert response.status_code == 422
    assert response.json()["error"] == "validation"


# --- full flow --------------------------------------------------------------------------


def test_full_flow_ingest_evaluate_page_and_ack(api, job_pt, cv_pt):
    client, service = api
    cv_id = ready(client, cv_pt)

    first = client.post("/v1/ingest", json=batch(job("1", job_pt), job("2", job_pt)))
    assert first.status_code == 202 and first.json() == {"accepted": 2, "duplicates": 0}
    again = client.post("/v1/ingest", json=batch(job("1", job_pt), job("2", job_pt)))
    assert again.json() == {"accepted": 0, "duplicates": 2}

    queued = client.get("/v1/status").json()["queue"]
    assert queued["queued"] == 2
    assert service.process_pending() == 2
    status = client.get("/v1/status").json()
    assert status["queue"] == {"queued": 0, "evaluating": 0, "evaluated": 2, "failed": 0}
    assert status["cv_id"] == cv_id
    assert status["llm"]["critic"] == {"provider": "openai_compatible", "model": "critic/model"}

    page1 = client.get("/v1/results", params={"limit": 1}).json()
    assert len(page1["items"]) == 1 and page1["next_cursor"]
    page2 = client.get("/v1/results", params={"limit": 1, "since": page1["next_cursor"]}).json()
    assert len(page2["items"]) == 1 and page2["next_cursor"] is None
    first_item, second_item = page1["items"][0], page2["items"][0]
    assert [first_item["job"]["external_id"], second_item["job"]["external_id"]] == ["1", "2"]
    assert first_item["cv_id"] == second_item["cv_id"] == cv_id
    assert first_item["job"]["url"] == "https://example.com/jobs/1"  # not normalized

    assert (
        client.post(
            "/v1/results/ack", json={"result_ids": [first_item["result_id"], "unknown-id"]}
        ).status_code
        == 204
    )
    states = client.post(
        "/v1/ingest/status", json={"keys": [key("1"), key("2"), key("404")]}
    ).json()["items"]
    assert [s["state"] for s in states] == ["stored", "evaluated", "unknown"]

    remaining = client.get("/v1/results").json()["items"]
    assert [r["result_id"] for r in remaining] == [second_item["result_id"]]
    assert client.post("/v1/ingest", json=batch(job("1", job_pt))).json()["duplicates"] == 1


def test_bad_cursor_is_422(api):
    client, _ = api
    assert client.get("/v1/results", params={"since": "garbage!!"}).status_code == 422


def test_changing_the_cv_keeps_old_results_and_tags_new_ones(api, job_pt, cv_pt):
    client, service = api
    old_cv = ready(client, cv_pt)
    client.post("/v1/ingest", json=batch(job("1", job_pt)))
    service.process_pending()

    new_cv = client.put("/v1/cv", json={"filename": "cv2.md", "text": cv_pt + "\nRust."})
    new_cv = new_cv.json()["cv_id"]
    assert new_cv != old_cv
    client.post("/v1/ingest", json=batch(job("2", job_pt)))
    assert service.process_pending() == 1  # job 1 is not evaluated again

    items = client.get("/v1/results").json()["items"]
    assert {i["job"]["external_id"]: i["cv_id"] for i in items} == {"1": old_cv, "2": new_cv}


def test_failed_evaluation_is_reported_and_can_be_resent(job_pt, cv_pt):
    class Broken:
        def analyze(self, job_text, cv_text):
            raise RuntimeError("boom")

    calls = {"n": 0}

    def flaky(config):
        calls["n"] += 1
        return Broken() if calls["n"] == 1 else heuristic_factory(config)

    client, service = make(flaky)
    ready(client, cv_pt)
    client.post("/v1/ingest", json=batch(job("1", job_pt)))
    service.process_pending()
    state = client.post("/v1/ingest/status", json={"keys": [key("1")]}).json()["items"][0]
    assert state["state"] == "failed"
    assert client.get("/v1/status").json()["queue"]["failed"] == 1

    client.put("/v1/llm-config", json=LLM_CONFIG)  # second factory call: a working matcher
    assert client.post("/v1/ingest", json=batch(job("1", job_pt))).json()["accepted"] == 1
    service.process_pending()
    assert [i["job"]["external_id"] for i in client.get("/v1/results").json()["items"]] == ["1"]


def test_same_cv_and_jobs_give_the_same_scores_in_the_same_order(job_pt, cv_pt):
    jobs = [
        job("a", job_pt),
        job("b", "Requisitos: Python, FastAPI, Docker, PostgreSQL e testes com pytest."),
        job("c", "Requirements: Kubernetes, Terraform, Go and five years of experience."),
    ]
    runs = []
    for _ in range(2):
        client, service = make()
        ready(client, cv_pt)
        client.post("/v1/ingest", json=batch(*jobs))
        service.process_pending()
        items = client.get("/v1/results").json()["items"]
        runs.append([(i["job"]["external_id"], i["report"]["score"]) for i in items])
    assert runs[0] == runs[1]
    assert [r[0] for r in runs[0]] == ["a", "b", "c"]


def test_api_keys_never_appear_in_any_response(api, job_pt, cv_pt):
    client, service = api
    ready(client, cv_pt)
    bad = {**LLM_CONFIG, "main": {**LLM_CONFIG["main"], "provider": "nope"}}
    assert client.put("/v1/llm-config", json=bad).status_code == 422
    client.post("/v1/ingest", json=batch(job("1", job_pt)))
    service.process_pending()
    client.get("/v1/status")
    client.get("/v1/results")
    assert client.bodies and all(SECRET_KEY not in body for body in client.bodies)
    assert SECRET_KEY not in repr(service)


def test_anthropic_provider_is_422_until_implemented(cv_pt):
    from automate_job.core_service import default_matcher_factory

    client, _ = make(default_matcher_factory)
    config = {"main": {**LLM_CONFIG["main"], "provider": "anthropic", "base_url": None}}
    response = client.put("/v1/llm-config", json=config)
    assert response.status_code == 422
    assert "Anthropic" in response.json()["detail"]
    assert client.get("/v1/status").json()["llm"]["main"] is None


def test_default_factory_builds_an_openai_compatible_matcher():
    from automate_job.core_service import default_matcher_factory

    matcher = default_matcher_factory(LlmConfig.model_validate(LLM_CONFIG))
    assert matcher.llm is not None and matcher.llm.model == "some/model"
    assert matcher.critic is not None and matcher.critic.model == "critic/model"
