import json
import math

import pytest

from automate_job.embeddings import HashingEmbedder
from automate_job.evals import e2e
from automate_job.schemas import (
    Assessment,
    Evidence,
    MatchReport,
    Requirement,
    Status,
)
from conftest import DATA

GOLD = [
    e2e.GoldRow("J1", "j1.md", "J1-R1", "Python", "must", "met", ("scripts em Python",)),
    e2e.GoldRow("J1", "j1.md", "J1-R2", "Kubernetes", "nice", "missing", ()),
    e2e.GoldRow("J1", "j1.md", "J1-R3", "Docker", "must", "partial", ("Docker",)),
]


def _report(statuses, quotes, mode="llm", extra=0, warnings=()):
    reqs = [Requirement(id=f"r{i}", text=g.requirement) for i, g in enumerate(GOLD, start=1)]
    reqs += [Requirement(id=f"x{i}", text=f"extra {i}") for i in range(extra)]
    assessments = [
        Assessment(
            requirement_id=r.id,
            status=st,
            rationale="",
            evidence=[Evidence(chunk_id="c", quote=q) for q in qs],
        )
        for r, st, qs in zip(reqs, statuses, quotes, strict=False)
    ]
    assessments += [
        Assessment(
            requirement_id=f"x{i}",
            status=Status.met,
            rationale="",
            evidence=[Evidence(chunk_id="c", quote="unrelated")],
        )
        for i in range(extra)
    ]
    return MatchReport(
        score=0,
        language="pt",
        mode=mode,
        requirements=reqs,
        assessments=assessments,
        gaps=[],
        suggestions=[],
        critic_rounds=0,
        unresolved_issues=[],
        warnings=list(warnings),
    )


def _run(config, rep, statuses, quotes, **kw):
    report = _report(statuses, quotes, **kw)
    run = e2e.score_run(GOLD, report, {0: 0, 1: 1, 2: 2})
    run.update(
        config=config, rep=rep, job_id="J1", cost_usd=0.0, prompt_tokens=10, completion_tokens=5
    )
    return run


def test_score_run_scores_quotes_only_on_matched_requirements():
    run = _run(
        "a",
        1,
        [Status.met, Status.missing, Status.met],
        [["Escrevi scripts em Python e PowerShell", "Linux"], [], ["Docker, Git"]],
        extra=2,
    )
    first, second, third = run["items"]
    assert (first["system"], first["relevant"]) == ("met", [True, False])
    assert second["quotes"] == [] and third["relevant"] == [True]
    assert run["unmatched_quotes"] == 2  # counted apart, never as wrong


def test_unmatched_gold_has_no_verdict():
    report = _report([Status.met], [["scripts em Python"]])
    run = e2e.score_run(GOLD, report, {0: 0})
    assert [i["system"] for i in run["items"]] == ["met", None, None]


def test_cohen_kappa():
    assert e2e.cohen_kappa([("met", "met"), ("missing", "missing")]) == 1.0
    # Always answering "met" agrees often but never beyond chance.
    assert e2e.cohen_kappa([("met", "met"), ("met", "met"), ("partial", "met")]) == 0.0
    assert math.isnan(e2e.cohen_kappa([]))


def test_bootstrap_mean():
    mean, lo, hi = e2e.bootstrap_mean([0.0, 1.0] * 30)
    assert mean == 0.5 and 0.3 < lo < 0.5 < hi < 0.7
    assert e2e.bootstrap_mean([1.0] * 5) == (1.0, 1.0, 1.0)


def test_summary_separates_failures_and_compares_with_always_met():
    good = [Status.met, Status.missing, Status.partial]
    runs = [
        _run("mimo-no-critic", 1, good, [["scripts em Python"], [], ["Docker"]]),
        _run(
            "mimo-no-critic",
            2,
            [Status.met, Status.missing, Status.missing],
            [["scripts em Python"], [], []],
        ),
        # a fallback run: excluded from quality, counted as a failure
        _run("mimo-no-critic", 3, [Status.missing] * 3, [[], [], []], mode="heuristic"),
        _run(
            "mimo-gemini-critic",
            1,
            [Status.missing, Status.met, Status.met],
            [[], ["unrelated"], ["unrelated"]],
            warnings=["Critic unavailable, semantic review skipped: x"],
        ),
    ]
    summary = e2e.summarize(runs)
    nc = summary["mimo-no-critic"]
    assert (nc["runs"], nc["failed_runs"]) == (3, 1)
    # per requirement: R1 1.0, R2 1.0, R3 0.5 -> mean 0.833
    assert nc["accuracy"][0] == pytest.approx(2.5 / 3)
    assert nc["always_met"][0] == pytest.approx(1 / 3)
    assert nc["unstable_requirements"] == (1, 3)
    assert nc["severe_errors"] == 0 and nc["recall_by_label"]["partial"] == (1, 2)
    assert nc["citation_precision"][0] == 1.0
    assert nc["evidence_found"][0] == pytest.approx(0.75)  # R1 1.0, R3 0.5
    assert nc["cost_usd"] is None  # an LLM configuration with no price set

    gem = summary["mimo-gemini-critic"]
    assert gem["critic_skipped_runs"] == 1 and gem["severe_errors"] == 2
    mean, lo, hi, n = e2e.paired(nc["per_requirement"], gem["per_requirement"], "accuracy")
    assert n == 3 and mean == pytest.approx((1 + 1 + 0.5) / 3)

    text = e2e.to_markdown(summary, 3, 1, "gold")
    assert "| mimo-no-critic | always met |" in text
    assert "| mimo-no-critic | mimo-gemini-critic |" in text
    assert "1/3 (+0 without critic)" not in text and "(+1 without critic)" in text
    assert "not measured (no price set)" in text


def test_heuristic_cost_is_zero_not_unmeasured():
    summary = e2e.summarize([_run("heuristic", 1, [Status.missing] * 3, [[], [], []])])
    assert summary["heuristic"]["cost_usd"] == 0.0


def _write_dataset(root):
    jobs = root / "jobs"
    jobs.mkdir(parents=True)
    posting = (DATA / "samples" / "job_ai_engineer_pt.md").read_text(encoding="utf-8")
    (jobs / "j1.md").write_text(f"id: J1\n- Texto copiado\n{posting}", encoding="utf-8")
    rows = [
        ("J1-R1", "Experiência com Python", "must", "met", ["Escrevi scripts em Python"]),
        ("J1-R2", "Conhecimento em Kubernetes", "nice", "missing", []),
        (
            "J1-R3",
            "Conhecimento em bancos de dados vetoriais",
            "must",
            "met",
            ["busca vetorial no Qdrant"],
        ),
    ]
    (root / "gold.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "job_id": "J1",
                    "job_file": "j1.md",
                    "req_id": r,
                    "requirement": t,
                    "kind": k,
                    "verdict": v,
                    "acceptable_quotes": q,
                },
                ensure_ascii=False,
            )
            + "\n"
            for r, t, k, v, q in rows
        ),
        encoding="utf-8",
    )


def test_main_runs_offline_on_gold_requirements(tmp_path, monkeypatch):
    for key in ("LLM_BASE_URL", "EMBED_BASE_URL", "CRITIC_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    _write_dataset(tmp_path / "data")
    cv = DATA / "eval" / "cvs" / "cv_pt_suporte.md"
    out = tmp_path / "out"
    code = e2e.main(
        [
            "--cv",
            str(cv),
            "--data",
            str(tmp_path / "data"),
            "--reps",
            "2",
            "--configs",
            "heuristic",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    runs = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == 2 and all(r["requirements"] == "gold" for r in runs)
    assert [e["text"] for e in runs[0]["extracted"]][0] == "Experiência com Python"
    report = (out / "e2e_eval.md").read_text()
    assert "## Verdicts" in report and "## Extraction" in report
    extraction = [json.loads(line) for line in (out / "extraction.jsonl").read_text().splitlines()]
    assert [r["extractor"] for r in extraction] == ["heuristic"]  # no LLM configured
    assert extraction[0]["n_gold"] == 3
    summary = json.loads((out / "e2e_eval.json").read_text())
    assert summary["heuristic"]["requirements_scored"] == 3


def test_match_requirements_is_one_to_one():
    embedder = HashingEmbedder()
    matches = e2e.match_requirements(
        ["Experiência com Python", "Experiência com Docker"],
        ["Experiência com Docker", "Experiência com Python", "Experiência com Python"],
        embedder,
    )
    assert matches[1] == 0 and matches[0] in (1, 2)  # each extracted item used once
    assert e2e.match_requirements([], ["x"], embedder) == {}


def test_is_relevant_quote():
    assert e2e.is_relevant_quote("Usei  DOCKER e Git", ("docker e git",))
    assert e2e.is_relevant_quote("Docker", ("Ferramentas: Docker, Git",))
    assert not e2e.is_relevant_quote("Linux", ("Docker",))
    assert not e2e.is_relevant_quote("  ", ("Docker",))
