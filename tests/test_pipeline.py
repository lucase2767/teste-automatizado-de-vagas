from automate_job.chunking import chunk_document
from automate_job.config import Settings
from automate_job.pipeline import Matcher, compute_score
from automate_job.schemas import Assessment, Requirement, RequirementKind, Status
from automate_job.text import squash
from conftest import FakeLLM

SETTINGS = Settings(top_k=50, max_critic_rounds=2)
REAL_QUOTE = "Escrevi scripts em Python e PowerShell"

EXTRACT = {
    "requirements": [
        {"text": "Experiência com Python", "kind": "must"},
        {"text": "Conhecimento em Kubernetes", "kind": "nice"},
    ]
}
FABRICATED = {
    "assessments": [
        {
            "requirement_id": "r1",
            "status": "met",
            "rationale": "Tem muita experiência.",
            "evidence": [{"chunk_id": "cv:0", "quote": "Especialista sênior em Python há 10 anos"}],
        },
        {"requirement_id": "r2", "status": "missing", "rationale": "Sem evidência."},
    ]
}


def _grounded(cv_text: str) -> dict:
    chunk = next(c for c in chunk_document("cv", cv_text, SETTINGS.chunker) if REAL_QUOTE in c.text)
    return {
        "assessments": [
            {
                "requirement_id": "r1",
                "status": "met",
                "rationale": "Usa Python no trabalho.",
                "evidence": [{"chunk_id": chunk.id, "quote": REAL_QUOTE}],
            }
        ]
    }


def test_critic_rejects_fabricated_quote_and_generator_fixes_it(job_pt, cv_pt):
    llm = FakeLLM(
        {
            "extract": [EXTRACT],
            "assess": [FABRICATED],
            "revise": [_grounded(cv_pt)],
            "critic": [{"verdicts": [{"requirement_id": "r1", "supported": True}]}],
            "suggest": [{"suggestions": ["Estude Kubernetes com um projeto pequeno."]}],
        }
    )
    report = Matcher(SETTINGS, llm=llm).analyze(job_pt, cv_pt)

    assert llm.steps == ["extract", "assess", "revise", "critic", "suggest"]
    assert report.mode == "llm"
    assert report.critic_rounds == 1
    assert report.unresolved_issues == []
    r1, r2 = report.assessments
    assert r1.status is Status.met and r1.evidence[0].quote == REAL_QUOTE
    assert r2.status is Status.missing
    assert report.score == 66.7  # must met (2/2) + nice missing (0/1)
    # Only the flagged requirement goes back to the generator, with the critic's reason.
    revise_prompt = llm.calls[2][1]
    assert 'requirement id="r1"' in revise_prompt and 'requirement id="r2"' not in revise_prompt
    assert "does not appear verbatim" in revise_prompt


def test_persistent_fabrication_is_downgraded_not_shown(job_pt, cv_pt):
    llm = FakeLLM(
        {
            "extract": [EXTRACT],
            "assess": [FABRICATED],
            "revise": [FABRICATED, FABRICATED],
            "suggest": [{"suggestions": []}],
        }
    )
    report = Matcher(SETTINGS, llm=llm).analyze(job_pt, cv_pt)

    assert report.critic_rounds == 2
    assert [a.status for a in report.assessments] == [Status.missing, Status.missing]
    assert report.assessments[0].evidence == []
    assert report.unresolved_issues and report.unresolved_issues[0].requirement_id == "r1"
    assert report.score == 0.0


def test_semantic_critic_can_send_work_back(job_pt, cv_pt):
    grounded = _grounded(cv_pt)
    first = {"assessments": grounded["assessments"] + FABRICATED["assessments"][1:]}
    partial = {"assessments": [{**grounded["assessments"][0], "status": "partial"}]}
    llm = FakeLLM(
        {
            "extract": [EXTRACT],
            "assess": [first],
            "critic": [
                {
                    "verdicts": [
                        {"requirement_id": "r1", "supported": False, "problem": "Só scripts."}
                    ]
                },
                {"verdicts": [{"requirement_id": "r1", "supported": True}]},
            ],
            "revise": [partial],
            "suggest": [{"suggestions": []}],
        }
    )
    report = Matcher(SETTINGS, llm=llm).analyze(job_pt, cv_pt)
    assert llm.steps == ["extract", "assess", "critic", "revise", "critic", "suggest"]
    assert report.assessments[0].status is Status.partial
    assert report.critic_rounds == 1


def test_heuristic_mode_runs_offline_and_only_quotes_the_cv(job_pt, cv_pt):
    report = Matcher(Settings()).analyze(job_pt, cv_pt)

    assert report.mode == "heuristic" and report.language == "pt"
    assert len(report.requirements) == 9
    kinds = [r.kind for r in report.requirements]
    assert kinds.count(RequirementKind.must) == 6 and kinds.count(RequirementKind.nice) == 3
    assert not any("remoto" in r.text for r in report.requirements)  # benefits are ignored
    assert 0 < report.score < 100
    for assessment in report.assessments:
        for evidence in assessment.evidence:
            assert squash(evidence.quote) in squash(cv_pt)
    status = {
        r.text: a.status for r, a in zip(report.requirements, report.assessments, strict=True)
    }
    assert status["Conhecimento em Kubernetes"] is Status.missing
    assert status["Experiência com Python"] is not Status.missing


def test_llm_failure_falls_back_to_heuristic_with_a_warning(job_pt, cv_pt):
    llm = FakeLLM({"extract": [EXTRACT]}, fail_on="assess")
    report = Matcher(SETTINGS, llm=llm).analyze(job_pt, cv_pt)
    assert report.mode == "heuristic"
    assert any("fell back" in w for w in report.warnings)
    assert len(report.assessments) == 2


def test_score_weights_must_haves_double():
    reqs = [
        Requirement(id="r1", text="a", kind=RequirementKind.must),
        Requirement(id="r2", text="b", kind=RequirementKind.nice),
    ]

    def score(s1, s2):
        return compute_score(
            reqs,
            [
                Assessment(requirement_id="r1", status=s1, rationale=""),
                Assessment(requirement_id="r2", status=s2, rationale=""),
            ],
        )

    assert score(Status.met, Status.met) == 100.0
    assert score(Status.missing, Status.met) == 33.3
    assert score(Status.partial, Status.missing) == 33.3
    assert compute_score([], []) == 0.0


def test_generator_is_called_in_batches(job_pt, cv_pt):
    llm = FakeLLM(
        {
            "extract": [EXTRACT],
            "assess": [
                {"assessments": [FABRICATED["assessments"][0]]},
                {"assessments": [FABRICATED["assessments"][1]]},
            ],
            "revise": [_grounded(cv_pt)],
            "critic": [{"verdicts": [{"requirement_id": "r1", "supported": True}]}],
            "suggest": [{"suggestions": []}],
        }
    )
    settings = Settings(top_k=50, max_critic_rounds=2, assess_batch_size=1)
    report = Matcher(settings, llm=llm).analyze(job_pt, cv_pt)
    assert llm.steps == ["extract", "assess", "assess", "revise", "critic", "suggest"]
    assert 'requirement id="r2"' not in llm.calls[1][1]
    assert 'requirement id="r1"' not in llm.calls[2][1]
    assert [a.status for a in report.assessments] == [Status.met, Status.missing]


def _two_quotes(cv_text: str) -> dict:
    """r1 cites one relevant quote and one unrelated quote; r2 is missing."""
    chunks = chunk_document("cv", cv_text, SETTINGS.chunker)
    good = next(c for c in chunks if REAL_QUOTE in c.text)
    other_quote = "Atendimento presencial a clientes leigos"
    other = next(c for c in chunks if other_quote in c.text)
    return {
        "assessments": [
            {
                "requirement_id": "r1",
                "status": "met",
                "rationale": "Usa Python.",
                "evidence": [
                    {"chunk_id": good.id, "quote": "- " + REAL_QUOTE},
                    {"chunk_id": other.id, "quote": other_quote},
                ],
            },
            FABRICATED["assessments"][1],
        ]
    }


def test_external_critic_removes_an_unrelated_quote_without_a_revision(job_pt, cv_pt):
    generator = FakeLLM(
        {"extract": [EXTRACT], "assess": [_two_quotes(cv_pt)], "suggest": [{"suggestions": []}]}
    )
    critic = FakeLLM(
        {
            "critic": [
                {
                    "verdicts": [
                        {"requirement_id": "r1", "supported": True, "irrelevant_quotes": [2]}
                    ]
                }
            ]
        }
    )
    critic.model = "reviewer-xl"
    report = Matcher(Settings(top_k=50), llm=generator, critic=critic).analyze(job_pt, cv_pt)

    assert generator.steps == ["extract", "assess", "suggest"]  # the critic never used it
    assert critic.steps == ["critic"]
    assert '<quote n="2">' in critic.calls[0][1]
    assert report.critic_model == "reviewer-xl" and report.critic_rounds == 0
    r1 = report.assessments[0]
    assert r1.status is Status.met
    assert [e.quote for e in r1.evidence] == [REAL_QUOTE]  # bullet marker stripped too
    assert [i.quote for i in report.removed_quotes] == ["Atendimento presencial a clientes leigos"]
    assert report.unresolved_issues == []


def test_claim_left_with_only_unrelated_quotes_is_downgraded(job_pt, cv_pt):
    generator = FakeLLM(
        {"extract": [EXTRACT], "assess": [_two_quotes(cv_pt)], "suggest": [{"suggestions": []}]}
    )
    critic = FakeLLM(
        {
            "critic": [
                {
                    "verdicts": [
                        {"requirement_id": "r1", "supported": True, "irrelevant_quotes": [1, 2]}
                    ]
                }
            ]
        }
    )
    report = Matcher(Settings(top_k=50), llm=generator, critic=critic).analyze(job_pt, cv_pt)
    assert report.assessments[0].status is Status.missing
    assert report.assessments[0].evidence == []


def test_critic_failure_keeps_the_llm_run(job_pt, cv_pt):
    generator = FakeLLM(
        {
            "extract": [EXTRACT],
            "assess": [
                {"assessments": _grounded(cv_pt)["assessments"] + FABRICATED["assessments"][1:]}
            ],
            "suggest": [{"suggestions": []}],
        }
    )
    critic = FakeLLM({}, fail_on="critic")
    report = Matcher(Settings(top_k=50), llm=generator, critic=critic).analyze(job_pt, cv_pt)
    assert report.mode == "llm"
    assert report.assessments[0].status is Status.met
    assert any("Critic unavailable" in w for w in report.warnings)


def test_review_history_records_each_round_and_revision(job_pt, cv_pt):
    llm = FakeLLM(
        {
            "extract": [EXTRACT],
            "assess": [FABRICATED],
            "revise": [_grounded(cv_pt)],
            "critic": [{"verdicts": [{"requirement_id": "r1", "supported": True}]}],
            "suggest": [{"suggestions": []}],
        }
    )
    report = Matcher(SETTINGS, llm=llm).analyze(job_pt, cv_pt)
    (review,) = report.critic_history  # the critic's final pass found nothing to record
    assert review.round == 0 and review.reviewer == "citation-check"
    assert [i.requirement_id for i in review.issues] == ["r1"]
    (rev,) = review.revisions
    assert rev.requirement_id == "r1"
    assert rev.status_before is Status.met and rev.status_after is Status.met
    assert rev.quotes_before == ["Especialista sênior em Python há 10 anos"]
    assert rev.quotes_after == [REAL_QUOTE]

    from automate_job.cli import render

    text = render(report)
    assert "Round 0 (citation-check):" in text
    assert "-> r1 revised: met -> met, quotes 1 -> 1" in text


def test_given_requirements_skip_extraction(job_pt, cv_pt):
    from automate_job.schemas import Requirement

    reqs = [Requirement(id="r1", text="Experiência com Python", kind=RequirementKind.must)]
    llm = FakeLLM(
        {
            "assess": [_grounded(cv_pt)],
            "critic": [{"verdicts": []}],
            "suggest": [{"suggestions": []}],
        }
    )
    report = Matcher(SETTINGS, llm=llm).analyze(job_pt, cv_pt, requirements=reqs)
    assert "extract" not in llm.steps
    assert [r.text for r in report.requirements] == ["Experiência com Python"]
    assert report.assessments[0].status is Status.met
