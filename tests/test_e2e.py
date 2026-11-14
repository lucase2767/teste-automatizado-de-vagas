from __future__ import annotations

import numpy as np
import pytest

from automate_job.config import Settings
from automate_job.evals.e2e import (
    CONFIGS,
    GoldRow,
    aggregate,
    config_settings,
    is_relevant_quote,
    load_job,
    match_requirements,
    score_run,
    t_interval,
)
from automate_job.schemas import (
    Assessment,
    Evidence,
    MatchReport,
    Requirement,
    RequirementKind,
    Status,
)


class TableEmbedder:
    """Returns fixed vectors for known texts, so the matching is checked without a model."""

    name = "table"

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array([self.table[t] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _report(requirements: list[tuple[str, str]], assessments: list[tuple[str, Status, list[str]]]):
    return MatchReport(
        score=0,
        language="en",
        mode="llm",
        requirements=[
            Requirement(id=i, text=t, kind=RequirementKind.must) for i, t in requirements
        ],
        assessments=[
            Assessment(
                requirement_id=rid,
                status=status,
                rationale="",
                evidence=[Evidence(chunk_id="c1", quote=q) for q in quotes],
            )
            for rid, status, quotes in assessments
        ],
        gaps=[],
        suggestions=[],
        critic_rounds=0,
        unresolved_issues=[],
    )


def _gold(req_id: str, verdict: str, quotes: tuple[str, ...] = ()) -> GoldRow:
    return GoldRow("J1", "job.md", req_id, f"requirement {req_id}", "must", verdict, quotes)


def test_match_is_one_to_one_and_respects_threshold():
    embedder = TableEmbedder(
        {
            "gold a": [1.0, 0.0],
            "gold b": [0.9, 0.1],
            "sys x": [1.0, 0.05],
            "sys y": [0.0, 1.0],
        }
    )
    matches = match_requirements(["gold a", "gold b"], ["sys x", "sys y"], embedder)
    # Both gold requirements are closest to "sys x", but only one can take it.
    assert matches == {0: 0}


def test_match_below_threshold_stays_unmatched():
    embedder = TableEmbedder({"gold": [1.0, 0.0], "sys": [0.0, 1.0]})
    assert match_requirements(["gold"], ["sys"], embedder) == {}


def test_relevant_quote_contains_or_is_contained():
    acceptable = ("Linguagens: Python, SQL",)
    assert is_relevant_quote("Linguagens: Python, SQL", acceptable)
    assert is_relevant_quote("Python, SQL", acceptable)  # fragment of the acceptable quote
    assert is_relevant_quote("Linguagens: Python, SQL e Git", acceptable)  # longer span
    assert not is_relevant_quote("Ferramentas: Docker, Git", acceptable)
    assert not is_relevant_quote("   ", acceptable)


def test_relevance_ignores_case_and_whitespace():
    assert is_relevant_quote("linguagens:   python,\nsql", ("Linguagens: Python, SQL",))


def test_score_run_counts_verdicts_and_citations():
    gold = [
        _gold("r1", "met", ("Linguagens: Python, SQL",)),
        _gold("r2", "missing"),
        _gold("r3", "partial", ("Backend: FastAPI",)),
    ]
    report = _report(
        [("s1", "python"), ("s2", "react"), ("s3", "fastapi"), ("s4", "extra")],
        [
            ("s1", Status.met, ["Linguagens: Python, SQL"]),
            ("s2", Status.missing, []),
            ("s3", Status.met, ["Backend: FastAPI", "Streamlit dashboards"]),
            ("s4", Status.met, ["Cursos de extensao"]),
        ],
    )
    matches = {0: 0, 1: 1, 2: 2}
    run = score_run(gold, report, matches)
    assert run["correct"] == 2  # r1 and r2 right, r3 said met but gold is partial
    assert run["citations_total"] == 4  # three on matched reqs, one on the unmatched extra
    assert run["citations_relevant"] == 2  # the streamlit quote and the extra one are not


def test_unmatched_gold_is_a_wrong_verdict():
    gold = [_gold("r1", "met", ("Linguagens: Python, SQL",)), _gold("r2", "met")]
    report = _report([("s1", "python")], [("s1", Status.met, ["Linguagens: Python, SQL"])])
    run = score_run(gold, report, match_requirements(["a", "b"], [], TableEmbedder({})))
    assert run["correct"] == 0
    assert run["n_matched"] == 0


def test_t_interval_three_repetitions():
    mean, lo, hi = t_interval([0.5, 0.6, 0.7])
    assert mean == pytest.approx(0.6)
    # sd = 0.1, half width = 4.303 * 0.1 / sqrt(3)
    assert hi - mean == pytest.approx(4.303 * 0.1 / np.sqrt(3))
    assert lo == pytest.approx(mean - (hi - mean))


def test_t_interval_single_value_has_zero_width():
    assert t_interval([0.4]) == (0.4, 0.4, 0.4)


def test_aggregate_uses_one_value_per_repetition():
    def run(config, rep, correct, n_gold=2):
        return {
            "config": config,
            "rep": rep,
            "n_gold": n_gold,
            "n_matched": n_gold,
            "correct": correct,
            "citations_total": 2,
            "citations_relevant": 1,
            "latency_ms": 1000.0,
            "cost_usd": 0.0,
            "llm_calls": 3,
            "mode": "llm",
            "warnings": [],
        }

    runs = [run("mimo-no-critic", rep, correct) for rep, correct in [(1, 2), (2, 1), (3, 2)]]
    summary = aggregate(runs)["mimo-no-critic"]
    mean, _, _ = summary["metrics"]["accuracy"]
    assert summary["reps"] == 3
    assert mean == pytest.approx(5 / 6)
    assert summary["per_rep"]["precision"] == [0.5, 0.5, 0.5]


def test_config_settings_disable_critic_as_documented():
    base = Settings(
        llm_base_url="http://localhost:11434/v1",
        llm_model="mimo",
        critic_base_url="https://example.invalid/v1",
        critic_model="gemini",
        critic_api_key="secret",
        llm_critic=True,
    )
    heuristic = config_settings("heuristic", base)
    assert heuristic.llm_base_url is None and not heuristic.llm_critic

    no_critic = config_settings("mimo-no-critic", base)
    assert no_critic.llm_model == "mimo" and not no_critic.llm_critic

    self_critic = config_settings("mimo-self-critic", base)
    assert self_critic.llm_critic and self_critic.critic_model == ""
    assert self_critic.critic_base_url is None and self_critic.critic_api_key == ""

    gemini = config_settings("mimo-gemini-critic", base)
    assert gemini.critic_model == "gemini" and gemini.llm_critic


def test_gemini_config_requires_critic_settings():
    with pytest.raises(ValueError, match="CRITIC_MODEL"):
        config_settings("mimo-gemini-critic", Settings(llm_base_url="http://x", llm_model="m"))


def test_all_configs_are_known():
    base = Settings(critic_base_url="https://x", critic_model="g")
    for name in CONFIGS:
        config_settings(name, base)


def test_load_job_drops_metadata_header(tmp_path):
    path = tmp_path / "job.md"
    path.write_text(
        "# Titulo\n\n- Id de avaliacao: J9\n- Texto copiado da pagina em 2026-11-13.\n\n"
        "Requisitos:\n- Python\n",
        encoding="utf-8",
    )
    assert load_job(path) == "Requisitos:\n- Python"
