import pytest
from fastapi.testclient import TestClient

from automate_job.api import app, get_matcher
from automate_job.config import Settings
from automate_job.pipeline import Matcher


@pytest.fixture
def client():
    matcher = Matcher(Settings())
    app.dependency_overrides[get_matcher] = lambda: matcher
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_reports_configuration(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["mode"] == "heuristic"
    assert body["retriever"] == "dense"


def test_analyze_returns_a_report_and_updates_stats(client, job_pt, cv_pt):
    response = client.post("/analyze", json={"job_text": job_pt, "cv_text": cv_pt})
    assert response.status_code == 200
    report = response.json()
    assert len(report["assessments"]) == len(report["requirements"]) == 9
    assert 0 <= report["score"] <= 100
    assert client.get("/stats").json()["requests"] == 1


def test_analyze_rejects_too_short_input(client):
    response = client.post("/analyze", json={"job_text": "curto", "cv_text": "curto"})
    assert response.status_code == 422


def test_upload_accepts_text_cv(client, job_pt, cv_pt):
    response = client.post(
        "/analyze/upload",
        data={"job_text": job_pt},
        files={"cv_file": ("cv.md", cv_pt.encode("utf-8"), "text/markdown")},
    )
    assert response.status_code == 200
    assert response.json()["language"] == "pt"


def test_upload_rejects_unsupported_and_broken_files(client, job_pt):
    docx = client.post(
        "/analyze/upload",
        data={"job_text": job_pt},
        files={"cv_file": ("cv.docx", b"PK\x03\x04", "application/octet-stream")},
    )
    assert docx.status_code == 422 and "Unsupported" in docx.json()["detail"]
    broken = client.post(
        "/analyze/upload",
        data={"job_text": job_pt},
        files={"cv_file": ("cv.pdf", b"this is not a pdf", "application/pdf")},
    )
    assert broken.status_code == 422
