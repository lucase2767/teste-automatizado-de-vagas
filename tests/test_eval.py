from collections import Counter

from automate_job.config import Settings
from automate_job.embeddings import HashingEmbedder
from automate_job.evals.dataset import covered_gold, load_cases, load_cvs
from automate_job.evals.metrics import (
    bootstrap_ci,
    hit_at_k,
    random_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from automate_job.evals.run import (
    build_report,
    error_report,
    evaluate,
    hit_within_budget,
    paired_table,
    run_grid,
)
from automate_job.retrieval import Scored
from automate_job.schemas import Chunk
from automate_job.text import clean_query
from conftest import DATA

EVAL = DATA / "eval"
GATE_LIFT = 0.15  # CI lower bound must beat the random-ranking MRR by this much


def test_metrics():
    ranked = [set(), {1}, set(), {0, 1}]
    assert hit_at_k(ranked, 1) == 0.0
    assert hit_at_k(ranked, 2) == 1.0
    assert recall_at_k(ranked, n_gold=2, k=2) == 0.5
    assert recall_at_k(ranked, n_gold=2, k=4) == 1.0
    assert reciprocal_rank(ranked) == 0.5
    assert reciprocal_rank([set(), set()]) == 0.0
    assert recall_at_k([], n_gold=1, k=3) == 0.0


def test_covered_gold_needs_half_of_the_span():
    gold = ((100, 120),)

    def chunk(start, end):
        return Chunk(id="c", doc_id="d", text="x", start=start, end=end)

    assert covered_gold(chunk(0, 110), gold) == {0}
    assert covered_gold(chunk(0, 109), gold) == set()
    assert covered_gold(chunk(300, 400), gold) == set()


def test_dataset_is_valid_and_balanced_across_language_pairs():
    cvs = load_cvs(EVAL)
    cases = load_cases(EVAL, cvs)  # raises if a gold snippet is absent or ambiguous
    assert len(cvs) == 6 and len(cases) == 48
    assert len({c.id for c in cases}) == 48
    assert Counter(c.pair for c in cases) == {
        "pt->pt": 12,
        "en->en": 12,
        "en->pt": 12,
        "pt->en": 12,
    }


def test_random_baseline_and_bootstrap():
    assert random_reciprocal_rank(1, 1) == 1.0
    assert random_reciprocal_rank(2, 1) == 0.75  # rank 1 or 2 with equal probability
    assert random_reciprocal_rank(4, 4) == 1.0
    assert random_reciprocal_rank(5, 0) == 0.0
    lo, hi = bootstrap_ci([0.0, 1.0] * 50)
    assert 0.35 < lo < 0.5 < hi < 0.65
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_default_configuration_clears_the_quality_gate():
    """Regression gate: the default retrieval setup must stay well above a random ranking."""
    cvs = load_cvs(EVAL)
    cases = load_cases(EVAL, cvs)
    settings = Settings()
    result = evaluate(cases, cvs, settings.chunker, settings.retriever, HashingEmbedder())
    assert result["n"] == 48
    assert 0 <= result["hit@1"] <= result["hit@3"] <= 1
    assert result["hit@1"] <= result["mrr"] <= 1
    assert result["mrr_ci95"][0] <= result["mrr"] <= result["mrr_ci95"][1]
    assert result["mrr_ci95"][0] >= result["random_mrr"] + GATE_LIFT


def test_hit_within_budget_counts_characters_not_chunks():
    def hit(n_chars):
        return Scored(Chunk(id="c", doc_id="d", text="x" * n_chars, start=0, end=n_chars), 1.0)

    assert hit_within_budget([hit(900)], [{0}]) == 1.0  # the first chunk always counts
    assert hit_within_budget([hit(300), hit(300)], [set(), {0}]) == 1.0  # exactly 600
    assert hit_within_budget([hit(300), hit(301)], [set(), {0}]) == 0.0
    assert hit_within_budget([hit(100)] * 7, [set()] * 6 + [{0}]) == 0.0
    assert hit_within_budget([], []) == 0.0


def test_ablations_and_paired_tables():
    cvs = load_cvs(EVAL)
    cases = load_cases(EVAL, cvs)
    small = HashingEmbedder(dim=64)  # stands in for "another embedding model"
    small.name = "tiny"
    embedders = [HashingEmbedder(), small]
    grid = run_grid(cases, cvs, embedders)

    # main grid: 4 chunkers x (bm25 + 2 embedders x (dense, hybrid)) + 2 no-heading x 2 dense
    assert len(grid["main"]) == 4 * 5 + 2 * 2
    assert all(r["queries"] == "raw" for r in grid["main"])
    assert len(grid["dense"]) == 6 * 2 * 2  # chunker variants x embedders x (raw, clean)
    clean = grid["dense"][("section", "hashing", True)]
    assert clean["queries"] == "clean"
    assert clean["cases"][0]["query"] == "ferramentas de visualização de dados e dashboards"

    a, b = grid["dense"][("section", "tiny", False)], grid["dense"][("section", "hashing", False)]
    row = paired_table([("section", a, b)], "tiny", "hashing").splitlines()[2]
    diffs = [x["rr"] - y["rr"] for x, y in zip(a["cases"], b["cases"], strict=True)]
    assert row.startswith("| section | ") and f"{sum(diffs) / len(diffs):+.3f} [" in row
    assert "*" in row  # a 64-dim hash is significantly worse than the 4096-dim one

    report = build_report(grid, embedders, len(cases), len(cvs))
    for heading in (
        "## Does tiny beat the hashing baseline?",
        "## Does the section heading help? (tiny, dense)",
        "## Does cleaning the query help? (hashing, dense)",
    ):
        assert heading in report
    errors = error_report(list(grid["dense"].values()), "tiny")
    assert "## section (no heading) / dense / tiny / clean queries:" in errors


def test_clean_query():
    assert clean_query("Hands-on experience with vector databases") == "vector databases"
    assert clean_query("Conhecimento em Kubernetes") == "Kubernetes"
    assert clean_query("Cloud certification is a plus") == "Cloud certification"
    assert clean_query("Experience") == "Experience"  # never returns an empty query
