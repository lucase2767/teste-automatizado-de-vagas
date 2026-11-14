"""End-to-end evaluation: verdict accuracy, citation precision, latency and cost.

    python -m automate_job.evals.e2e --cv path/to/cv.pdf --reps 3

Every configuration runs the whole pipeline (requirement extraction, retrieval, generation,
critic, enforcement) on each labeled job. Gold requirements are matched to the extracted ones
by embedding similarity, so an extraction miss counts as a wrong verdict. Each repetition gives
one value per metric; the report shows the mean and a 95% t-interval across repetitions.

The labels live in data/eval/e2e/gold.jsonl and were written before any model was run.
The CV is passed on the command line: its text is personal and is not stored in the repository.
Raw per-run output includes CV quotes, so it goes to reports/e2e/runs.jsonl, which is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import Settings, load_settings
from ..embeddings import Embedder
from ..ingest import load_text
from ..observability import Tracer
from ..pipeline import Matcher, build_embedder
from ..text import squash

CONFIGS = ("heuristic", "mimo-no-critic", "mimo-self-critic", "mimo-gemini-critic")
# A gold requirement matches an extracted one only above this bge-m3 cosine similarity.
MATCH_THRESHOLD = 0.6
# Two-sided 95% Student t critical values by degrees of freedom (repetitions minus one).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
TEXT_MARKER = "- Texto copiado"


@dataclass(frozen=True)
class GoldRow:
    job_id: str
    job_file: str
    req_id: str
    requirement: str
    kind: str
    verdict: str
    acceptable_quotes: tuple[str, ...]


def load_gold(path: Path) -> list[GoldRow]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        rows.append(
            GoldRow(
                job_id=raw["job_id"],
                job_file=raw["job_file"],
                req_id=raw["req_id"],
                requirement=raw["requirement"],
                kind=raw["kind"],
                verdict=raw["verdict"],
                acceptable_quotes=tuple(raw["acceptable_quotes"]),
            )
        )
    return rows


def load_job(path: Path) -> str:
    """The posting text, without the metadata header written when the posting was copied."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(TEXT_MARKER))
    return "\n".join(lines[start + 1 :]).strip()


def config_settings(name: str, base: Settings) -> Settings:
    """Settings for one configuration. The base comes from the environment and .env."""
    if name == "heuristic":
        return replace(base, llm_base_url=None, llm_model="", llm_critic=False, **_no_critic())
    if name == "mimo-no-critic":
        return replace(base, llm_critic=False, **_no_critic())
    if name == "mimo-self-critic":
        return replace(base, llm_critic=True, **_no_critic())
    if name == "mimo-gemini-critic":
        if not (base.critic_model and base.critic_base_url):
            raise ValueError("mimo-gemini-critic needs CRITIC_MODEL and CRITIC_BASE_URL in .env")
        return replace(base, llm_critic=True)
    raise ValueError(f"unknown configuration {name!r}")


def _no_critic() -> dict:
    return {"critic_base_url": None, "critic_model": "", "critic_api_key": ""}


def match_requirements(
    gold_texts: list[str], system_texts: list[str], embedder: Embedder
) -> dict[int, int]:
    """One-to-one greedy match: gold index -> extracted index, by cosine similarity."""
    if not gold_texts or not system_texts:
        return {}
    gold_vecs = embedder.embed(gold_texts)
    sys_vecs = embedder.embed(system_texts)
    sims = gold_vecs @ sys_vecs.T
    pairs = sorted(
        (
            (float(sims[g, s]), g, s)
            for g in range(len(gold_texts))
            for s in range(len(system_texts))
        ),
        reverse=True,
    )
    matched: dict[int, int] = {}
    used: set[int] = set()
    for sim, g, s in pairs:
        if sim < MATCH_THRESHOLD:
            break
        if g in matched or s in used:
            continue
        matched[g] = s
        used.add(s)
    return matched


def is_relevant_quote(quote: str, acceptable: tuple[str, ...]) -> bool:
    """A cited quote is relevant when it and an acceptable quote contain one another."""
    q = squash(quote)
    if not q:
        return False
    return any(q in squash(a) or squash(a) in q for a in acceptable)


def score_run(gold: list[GoldRow], report, matches: dict[int, int]) -> dict:
    """Metrics for one pipeline run over the gold requirements of one job."""
    assessments = {a.requirement_id: a for a in report.assessments}
    extracted = report.requirements
    matched_ids = {extracted[s].id: g for g, s in matches.items()}

    correct = 0
    verdicts = []
    relevant_quotes = 0
    total_quotes = 0
    for g_idx, row in enumerate(gold):
        s_idx = matches.get(g_idx)
        if s_idx is None:
            verdicts.append({"req_id": row.req_id, "gold": row.verdict, "system": None})
            continue
        assessment = assessments.get(extracted[s_idx].id)
        status = assessment.status.value if assessment else None
        verdicts.append({"req_id": row.req_id, "gold": row.verdict, "system": status})
        if status == row.verdict:
            correct += 1
        for evidence in assessment.evidence if assessment else []:
            total_quotes += 1
            relevant_quotes += is_relevant_quote(evidence.quote, row.acceptable_quotes)

    # Quotes attached to extracted requirements that matched no gold requirement count as wrong.
    for assessment in report.assessments:
        if assessment.requirement_id in matched_ids:
            continue
        total_quotes += len(assessment.evidence)

    return {
        "n_gold": len(gold),
        "n_matched": len(matches),
        "n_extracted": len(extracted),
        "correct": correct,
        "verdicts": verdicts,
        "citations_total": total_quotes,
        "citations_relevant": relevant_quotes,
        "mode": report.mode,
        "critic_rounds": report.critic_rounds,
        "critic_model": report.critic_model,
        "warnings": list(report.warnings),
        "latency_ms": report.latency_ms,
    }


def run_job(
    config: str,
    rep: int,
    job_id: str,
    job_text: str,
    cv_text: str,
    gold: list[GoldRow],
    settings: Settings,
    embedder: Embedder,
) -> dict:
    tracer = Tracer()
    matcher = Matcher(settings=settings, tracer=tracer, embedder=embedder)
    started = time.perf_counter()
    report = matcher.analyze(job_text, cv_text)
    wall_ms = (time.perf_counter() - started) * 1000
    matches = match_requirements(
        [g.requirement for g in gold],
        [r.text for r in report.requirements],
        embedder,
    )
    run = score_run(gold, report, matches)
    summary = tracer.summary()
    run.update(
        {
            "config": config,
            "rep": rep,
            "job_id": job_id,
            "wall_ms": round(wall_ms, 1),
            "llm_calls": summary["llm_calls"],
            "llm_errors": summary["llm_errors"],
            "prompt_tokens": summary["prompt_tokens"],
            "completion_tokens": summary["completion_tokens"],
            "cost_usd": summary["cost_usd"],
            "by_step": summary["by_step"],
            "extracted": [
                {"id": r.id, "text": r.text, "kind": r.kind.value} for r in report.requirements
            ],
            "assessments": [
                {
                    "requirement_id": a.requirement_id,
                    "status": a.status.value,
                    "quotes": [e.quote for e in a.evidence],
                }
                for a in report.assessments
            ],
        }
    )
    return run


def t_interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and 95% t-interval across repetitions. With fewer than 2 values, width is 0."""
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return mean, mean, mean
    if n - 1 not in T95:
        raise ValueError(f"no t value for {n} repetitions")
    half = T95[n - 1] * statistics.stdev(values) / math.sqrt(n)
    return mean, mean - half, mean + half


def aggregate(runs: list[dict]) -> dict[str, dict]:
    """Per configuration: one value per repetition for each metric, then mean and interval."""
    by_config: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        by_config[run["config"]].append(run)
    out: dict[str, dict] = {}
    for config, items in by_config.items():
        reps = sorted({r["rep"] for r in items})
        per_rep = {"accuracy": [], "precision": [], "latency_s": [], "cost_usd": []}
        calls, unmatched = [], []
        for rep in reps:
            group = [r for r in items if r["rep"] == rep]
            n_gold = sum(r["n_gold"] for r in group)
            citations = sum(r["citations_total"] for r in group)
            relevant = sum(r["citations_relevant"] for r in group)
            per_rep["accuracy"].append(sum(r["correct"] for r in group) / n_gold)
            per_rep["precision"].append(relevant / citations if citations else 0.0)
            per_rep["latency_s"].append(statistics.fmean(r["latency_ms"] for r in group) / 1000)
            per_rep["cost_usd"].append(sum(r["cost_usd"] for r in group))
            calls.append(statistics.fmean(r["llm_calls"] for r in group))
            unmatched.append(sum(r["n_gold"] - r["n_matched"] for r in group))
        fallbacks = sum(1 for r in items if r["config"] != "heuristic" and r["mode"] != "llm")
        out[config] = {
            "reps": len(reps),
            "metrics": {k: t_interval(v) for k, v in per_rep.items()},
            "per_rep": per_rep,
            "llm_calls_per_job": round(statistics.fmean(calls), 1),
            "unmatched_gold_per_rep": unmatched,
            "heuristic_fallbacks": fallbacks,
            "critic_warnings": sum(
                1 for r in items for w in r["warnings"] if "Critic unavailable" in w
            ),
        }
    return out


def _fmt(triple: tuple[float, float, float], pct: bool = False, money: bool = False) -> str:
    mean, lo, hi = triple
    if pct:
        return f"{mean:.1%} [{lo:.1%}, {hi:.1%}]"
    if money:
        return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def to_markdown(summary: dict[str, dict], n_gold: int, n_jobs: int) -> str:
    lines = [
        "# End-to-end evaluation\n",
        f"{n_gold} gold requirements over {n_jobs} postings. Each repetition runs every "
        "posting once; values are the mean across repetitions with a 95% t-interval "
        "(df = repetitions - 1).\n",
        "| configuration | verdict accuracy | citation precision | latency s | cost USD "
        "| LLM calls/job | unmatched gold per rep | fallbacks |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for config in CONFIGS:
        if config not in summary:
            continue
        s = summary[config]
        m = s["metrics"]
        lines.append(
            f"| {config} | {_fmt(m['accuracy'], pct=True)} | {_fmt(m['precision'], pct=True)} | "
            f"{_fmt(m['latency_s'])} | {_fmt(m['cost_usd'], money=True)} | "
            f"{s['llm_calls_per_job']} | {s['unmatched_gold_per_rep']} "
            f"| {s['heuristic_fallbacks']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automate_job e2e")
    parser.add_argument("--cv", required=True, help="CV file (.pdf, .md or .txt)")
    parser.add_argument("--data", default="data/eval/e2e", help="Gold labels and postings")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per configuration")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument("--out", default="reports/e2e", help="Where to write results")
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    gold = load_gold(data_dir / "gold.jsonl")
    jobs: dict[str, str] = {}
    gold_by_job: dict[str, list[GoldRow]] = defaultdict(list)
    for row in gold:
        gold_by_job[row.job_id].append(row)
        if row.job_id not in jobs:
            jobs[row.job_id] = load_job(data_dir / "jobs" / row.job_file)
    cv_text = load_text(args.cv)

    base = load_settings()
    embedder = build_embedder(base)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "runs.jsonl"
    runs: list[dict] = []
    with raw_path.open("w", encoding="utf-8") as raw:
        for rep in range(1, args.reps + 1):
            for config in args.configs:
                settings = config_settings(config, base)
                for job_id, job_text in jobs.items():
                    run = run_job(
                        config,
                        rep,
                        job_id,
                        job_text,
                        cv_text,
                        gold_by_job[job_id],
                        settings,
                        embedder,
                    )
                    runs.append(run)
                    raw.write(json.dumps(run, ensure_ascii=False) + "\n")
                    raw.flush()
                    print(
                        f"rep {rep} {config:18s} {job_id}: "
                        f"{run['correct']}/{run['n_gold']} verdicts, "
                        f"{run['citations_relevant']}/{run['citations_total']} relevant quotes, "
                        f"{run['latency_ms'] / 1000:.1f} s, mode={run['mode']}",
                        flush=True,
                    )

    summary = aggregate(runs)
    report = to_markdown(summary, len(gold), len(jobs))
    (out_dir / "e2e_eval.md").write_text(report, encoding="utf-8")
    (out_dir / "e2e_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=list), encoding="utf-8"
    )
    print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
