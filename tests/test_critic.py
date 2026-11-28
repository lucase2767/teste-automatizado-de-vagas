from automate_job.chunking import chunk_document
from automate_job.critic import enforce, verify_citations
from automate_job.retrieval import Scored
from automate_job.schemas import (
    Assessment,
    CriticIssue,
    Evidence,
    IssueKind,
    Requirement,
    Status,
)

CV = "## Experience\n- Built REST APIs with FastAPI.\n- Ran Postgres in production for 2 years.\n"
REQS = [Requirement(id="r1", text="API development"), Requirement(id="r2", text="Kubernetes")]


def _retrieved():
    chunks = chunk_document("cv", CV, "section")
    return {"r1": [Scored(c, 1.0) for c in chunks], "r2": [Scored(c, 0.1) for c in chunks]}, chunks


def _assessment(req_id, status, quote=None, chunk_id="cv:0"):
    evidence = [Evidence(chunk_id=chunk_id, quote=quote)] if quote else []
    return Assessment(requirement_id=req_id, status=status, rationale="why", evidence=evidence)


def test_valid_citations_pass_despite_whitespace_and_case():
    retrieved, _ = _retrieved()
    assessments = [
        _assessment("r1", Status.met, "built rest  APIs with fastapi"),
        _assessment("r2", Status.missing),
    ]
    assert verify_citations(REQS, assessments, retrieved) == []


def test_fabricated_quote_is_flagged():
    retrieved, _ = _retrieved()
    assessments = [
        _assessment("r1", Status.met, "Led a team of 12 API engineers"),
        _assessment("r2", Status.missing),
    ]
    issues = verify_citations(REQS, assessments, retrieved)
    assert [(i.requirement_id, i.kind) for i in issues] == [("r1", IssueKind.citation)]


def test_unknown_chunk_missing_evidence_and_missing_assessment_are_flagged():
    retrieved, _ = _retrieved()
    assessments = [_assessment("r1", Status.met, "Built REST APIs with FastAPI", chunk_id="cv:99")]
    issues = verify_citations(REQS, assessments, retrieved)
    assert {(i.requirement_id, i.kind) for i in issues} == {
        ("r1", IssueKind.citation),
        ("r2", IssueKind.coverage),
    }
    issues = verify_citations(REQS[:1], [_assessment("r1", Status.partial)], retrieved)
    assert "needs at least one quote" in issues[0].problem


def test_enforce_fails_closed():
    retrieved, _ = _retrieved()
    assessments = [_assessment("r1", Status.met, "Led a team of 12 API engineers")]
    issues = verify_citations(REQS, assessments, retrieved)
    final = enforce(REQS, assessments, retrieved, issues, "en")
    assert [a.status for a in final] == [Status.missing, Status.missing]
    assert all(a.evidence == [] for a in final)
    assert "Downgraded" in final[0].rationale


def test_enforce_keeps_valid_evidence_and_downgrades_unsupported_claims():
    retrieved, _ = _retrieved()
    assessments = [
        Assessment(
            requirement_id="r1",
            status=Status.met,
            rationale="why",
            evidence=[
                Evidence(chunk_id="cv:0", quote="Built REST APIs with FastAPI"),
                Evidence(chunk_id="cv:0", quote="Designed the public API gateway"),
            ],
        ),
        _assessment("r2", Status.met, "Ran Postgres in production"),
    ]
    support = [CriticIssue(requirement_id="r2", kind=IssueKind.support, problem="off-topic")]
    final = enforce(REQS, assessments, retrieved, support, "en")
    assert final[0].status is Status.met
    assert [e.quote for e in final[0].evidence] == ["Built REST APIs with FastAPI"]
    assert final[1].status is Status.partial


def test_enforce_does_not_downgrade_twice_after_a_revision():
    retrieved, _ = _retrieved()
    support = [CriticIssue(requirement_id="r1", kind=IssueKind.support, problem="weak")]
    revised = [_assessment("r1", Status.partial, "Built REST APIs with FastAPI")]

    # The revision already lowered met -> partial: the open complaint changes nothing more.
    final = enforce(REQS[:1], revised, retrieved, support, "en", {"r1": Status.met})
    assert final[0].status is Status.partial

    # Never revised (or revised without lowering): downgraded one level, as before.
    final = enforce(REQS[:1], revised, retrieved, support, "en", {"r1": Status.partial})
    assert final[0].status is Status.missing
    final = enforce(REQS[:1], revised, retrieved, support, "en")
    assert final[0].status is Status.missing
