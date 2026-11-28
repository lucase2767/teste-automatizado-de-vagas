"""End-to-end evaluation: extraction, verdicts and citations, measured separately.

    python -m automate_job.evals.e2e --cv path/to/cv.pdf --reps 3

Two parts, because they fail for different reasons:

1. Extraction. The extractor runs on every posting (`--extract-reps` times with the LLM, once
   with the heuristic). Gold requirements are matched to extracted ones by embedding
   similarity; the report gives recall, over-extraction and stability.
2. Assessment. By default every configuration receives the *gold* requirements, so the
   assessors and critics are compared on identical inputs and an extraction miss cannot
   count as a wrong verdict. `--requirements extracted` runs the whole pipeline instead, as
   before, for a single end-to-end number.

Metrics are computed per requirement and compared between configurations with a paired
bootstrap over requirements. Each configuration is also compared with the "always met"
baseline, which on a set of postings the candidate applied to is far from trivial.
Runs that fell back to the heuristic count as failures, reported apart from quality.

The labels live in data/eval/e2e/gold.jsonl and were written before any model was run.
The CV is passed on the command line: its text is personal and is not stored in the repository.
Raw per-run output includes CV quotes, so it goes to reports/e2e/, which is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import Settings, load_settings
from ..embeddings import Embedder
from ..extract import extract_requirements
from ..ingest import load_text
from ..llm import LLMError, build_llm
from ..observability import Tracer
from ..pipeline import Matcher, build_embedder
from ..schemas import Requirement, RequirementKind
from ..text import squash

CONFIGS = ("heuristic", "mimo-no-critic", "mimo-self-critic", "mimo-gemini-critic")
LLM_CONFIGS = CONFIGS[1:]
LABELS = ("met", "partial", "missing")
# A gold requirement matches an extracted one only above this bge-m3 cosine similarity.
MATCH_THRESHOLD = 0.6
TEXT_MARKER = "- Texto copiado"
BOOTSTRAP_SAMPLES = 4000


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


def gold_requirements(gold: list[GoldRow]) -> list[Requirement]:
    """Gold rows as pipeline requirements. Short ids keep the prompts compact."""
    return [
        Requirement(id=f"r{i}", text=row.requirement, kind=RequirementKind(row.kind))
        for i, row in enumerate(gold, start=1)
    ]


# --------------------------------------------------------------------------- matching


def match_requirements(
    gold_texts: list[str], system_texts: list[str], embedder: Embedder
) -> dict[int, int]:
    """One-to-one greedy match: gold index -> extracted index, by cosine similarity."""
    if not gold_texts or not system_texts:
        return {}
    sims = embedder.embed(gold_texts) @ embedder.embed(system_texts).T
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


# --------------------------------------------------------------------------- one run


def score_run(gold: list[GoldRow], report, matches: dict[int, int]) -> dict:
    """Per-requirement results for one pipeline run over the gold requirements of one job.

    Quotes are scored only for requirements matched to the gold set. Quotes attached to
    extracted requirements with no gold counterpart cannot be judged against the labels, so
    they are counted apart (`unmatched_quotes`) instead of being counted as wrong.
    """
    assessments = {a.requirement_id: a for a in report.assessments}
    extracted = report.requirements
    matched_ids = {extracted[s].id for s in matches.values()}

    items = []
    for g_idx, row in enumerate(gold):
        s_idx = matches.get(g_idx)
        assessment = assessments.get(extracted[s_idx].id) if s_idx is not None else None
        quotes = [e.quote for e in assessment.evidence] if assessment else []
        items.append(
            {
                "req_id": row.req_id,
                "gold": row.verdict,
                "system": assessment.status.value if assessment else None,
                "quotes": quotes,
                "relevant": [is_relevant_quote(q, row.acceptable_quotes) for q in quotes],
                "has_acceptable": bool(row.acceptable_quotes),
            }
        )
    unmatched_quotes = sum(
        len(a.evidence) for a in report.assessments if a.requirement_id not in matched_ids
    )
    return {
        "n_gold": len(gold),
        "n_matched": len(matches),
        "n_extracted": len(extracted),
        "items": items,
        "unmatched_quotes": unmatched_quotes,
        "mode": report.mode,
        "critic_rounds": report.critic_rounds,
        "critic_model": report.critic_model,
        "critic_skipped": any("Critic unavailable" in w for w in report.warnings),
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
    use_gold_requirements: bool,
) -> dict:
    tracer = Tracer()
    matcher = Matcher(settings=settings, tracer=tracer, embedder=embedder)
    given = gold_requirements(gold) if use_gold_requirements else None
    started = time.perf_counter()
    report = matcher.analyze(job_text, cv_text, requirements=given)
    wall_ms = (time.perf_counter() - started) * 1000
    if use_gold_requirements:
        matches = {i: i for i in range(len(gold))}
    else:
        matches = match_requirements(
            [g.requirement for g in gold], [r.text for r in report.requirements], embedder
        )
    run = score_run(gold, report, matches)
    summary = tracer.summary()
    run.update(
        {
            "config": config,
            "rep": rep,
            "job_id": job_id,
            "requirements": "gold" if use_gold_requirements else "extracted",
            "wall_ms": round(wall_ms, 1),
            "llm_calls": summary["llm_calls"],
            "llm_errors": summary["llm_errors"],
            "prompt_tokens": summary["prompt_tokens"],
            "completion_tokens": summary["completion_tokens"],
            "cost_usd": summary["cost_usd"],
            "by_step": summary["by_step"],
            "critic_history": [r.model_dump(mode="json") for r in report.critic_history],
            "extracted": [
                {"id": r.id, "text": r.text, "kind": r.kind.value} for r in report.requirements
            ],
        }
    )
    return run


def failed(run: dict) -> bool:
    """An LLM configuration that ended in heuristic mode did not run as configured."""
    return run["config"] != "heuristic" and run["mode"] != "llm"


# --------------------------------------------------------------------------- statistics


def bootstrap_mean(
    values: list[float], samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile 95% interval, resampling the values (one per requirement)."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(samples))
    return sum(values) / n, means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    """Agreement between gold and system beyond what their label frequencies give by chance."""
    if not pairs:
        return float("nan")
    n = len(pairs)
    observed = sum(g == s for g, s in pairs) / n
    gold_freq = Counter(g for g, _ in pairs)
    sys_freq = Counter(s for _, s in pairs)
    expected = sum(gold_freq[label] * sys_freq[label] for label in LABELS) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def per_requirement(runs: list[dict]) -> dict[str, dict]:
    """For one configuration: per gold requirement, the means over its successful runs.

    accuracy: share of runs with the gold verdict. precision: mean, over runs that cited
    anything, of the share of relevant quotes. found: share of runs that cited at least one
    relevant quote, for requirements whose gold has acceptable quotes.
    """
    acc: dict[str, list[float]] = defaultdict(list)
    prec: dict[str, list[float]] = defaultdict(list)
    found: dict[str, list[float]] = defaultdict(list)
    statuses: dict[str, list[str]] = defaultdict(list)
    gold: dict[str, str] = {}
    for run in runs:
        if failed(run):
            continue
        for item in run["items"]:
            req = item["req_id"]
            gold[req] = item["gold"]
            if item["system"] is None:
                continue  # not extracted (only possible with --requirements extracted)
            statuses[req].append(item["system"])
            acc[req].append(float(item["system"] == item["gold"]))
            if item["quotes"]:
                prec[req].append(sum(item["relevant"]) / len(item["quotes"]))
            if item["gold"] != "missing" and item["has_acceptable"]:
                found[req].append(float(any(item["relevant"])))
    return {
        req: {
            "gold": gold[req],
            "accuracy": statistics.fmean(acc[req]) if acc[req] else None,
            "always_met": float(gold[req] == "met"),
            "precision": statistics.fmean(prec[req]) if prec[req] else None,
            "found": statistics.fmean(found[req]) if found[req] else None,
            "statuses": statuses[req],
        }
        for req in gold
    }


def summarize(runs: list[dict]) -> dict[str, dict]:
    by_config: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        by_config[run["config"]].append(run)
    out: dict[str, dict] = {}
    for config, items in by_config.items():
        ok = [r for r in items if not failed(r)]
        pairs = [
            (i["gold"], i["system"]) for r in ok for i in r["items"] if i["system"] is not None
        ]
        reqs = per_requirement(items)

        def metric(key: str, reqs: dict[str, dict] = reqs) -> tuple[float, float, float]:
            return bootstrap_mean([v[key] for v in reqs.values() if v[key] is not None])

        cited = [q for r in ok for i in r["items"] for q in i["relevant"]]
        varied = [v for v in reqs.values() if len(v["statuses"]) >= 2]
        llm_runs = [r for r in items if r["config"] != "heuristic"]
        cost = sum(r["cost_usd"] for r in items)
        out[config] = {
            "runs": len(items),
            "failed_runs": sum(failed(r) for r in items),
            "critic_skipped_runs": sum(r["critic_skipped"] for r in items),
            "requirements_scored": sum(v["accuracy"] is not None for v in reqs.values()),
            "accuracy": metric("accuracy"),
            "always_met": bootstrap_mean(
                [v["always_met"] for v in reqs.values() if v["accuracy"] is not None]
            ),
            "kappa": cohen_kappa(pairs),
            "severe_errors": sum({g, s} == {"met", "missing"} for g, s in pairs),
            "verdicts": len(pairs),
            "recall_by_label": {
                label: (
                    sum(g == s == label for g, s in pairs),
                    sum(g == label for g, _ in pairs),
                )
                for label in LABELS
            },
            "confusion": {f"{g}->{s}": n for (g, s), n in sorted(Counter(pairs).items())},
            "citation_precision": metric("precision"),
            "citation_precision_micro": (sum(cited) / len(cited)) if cited else None,
            "evidence_found": metric("found"),
            "quotes_per_verdict": len(cited) / len(pairs) if pairs else 0.0,
            "unmatched_quotes": sum(r["unmatched_quotes"] for r in ok),
            "unstable_requirements": (
                sum(len(set(v["statuses"])) > 1 for v in varied),
                len(varied),
            ),
            "latency_s": statistics.fmean(r["latency_ms"] for r in items) / 1000,
            "tokens_per_job": statistics.fmean(
                r["prompt_tokens"] + r["completion_tokens"] for r in items
            ),
            # Zero cost on an LLM configuration means no price was configured, not free.
            "cost_usd": cost if cost or not llm_runs else None,
            "per_requirement": reqs,
        }
    return out


def paired(
    a: dict[str, dict], b: dict[str, dict], key: str, b_key: str | None = None
) -> tuple[float, float, float, int]:
    """Mean per-requirement difference a - b with a bootstrap interval over requirements
    that both configurations scored. `b_key` compares against another column of b."""
    b_key = b_key or key
    diffs = [
        a[req][key] - b[req][b_key]
        for req in a
        if req in b and a[req][key] is not None and b[req][b_key] is not None
    ]
    mean, lo, hi = bootstrap_mean(diffs)
    return mean, lo, hi, len(diffs)


# --------------------------------------------------------------------------- extraction


def evaluate_extraction(
    jobs: dict[str, str],
    gold_by_job: dict[str, list[GoldRow]],
    base: Settings,
    embedder: Embedder,
    reps: int,
) -> list[dict]:
    """Run the extractor alone and match its output to the gold requirements."""
    records = []
    llm = build_llm(base, Tracer())
    extractors = [("heuristic", None, 1)] + ([("llm", llm, reps)] if llm else [])
    for name, client, n in extractors:
        for rep in range(1, n + 1):
            for job_id, job_text in jobs.items():
                gold = gold_by_job[job_id]
                try:
                    extracted = extract_requirements(job_text, client)
                    error = None
                except LLMError as exc:
                    extracted, error = [], str(exc)
                matches = match_requirements(
                    [g.requirement for g in gold], [r.text for r in extracted], embedder
                )
                records.append(
                    {
                        "extractor": name,
                        "rep": rep,
                        "job_id": job_id,
                        "n_gold": len(gold),
                        "n_extracted": len(extracted),
                        "n_matched": len(matches),
                        "missed": [gold[g].req_id for g in range(len(gold)) if g not in matches],
                        "extracted": [r.text for r in extracted],
                        "error": error,
                    }
                )
                print(
                    f"extract {name:9s} rep {rep} {job_id}: {len(matches)}/{len(gold)} gold "
                    f"found, {len(extracted)} extracted" + (f", ERROR {error}" if error else ""),
                    flush=True,
                )
    return records


def extraction_markdown(records: list[dict]) -> str:
    lines = [
        "## Extraction\n",
        "Gold requirements found among the extracted ones (embedding cosine >= "
        f"{MATCH_THRESHOLD}, one-to-one). Over-extraction: extracted requirements with no "
        "gold counterpart, which may be legitimate requirements the labels left out.\n",
        "| extractor | runs | recall | recall range across runs of a job | extracted per job "
        "| over-extraction per job | errors |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for name in dict.fromkeys(r["extractor"] for r in records):
        rs = [r for r in records if r["extractor"] == name]
        recall = sum(r["n_matched"] for r in rs) / sum(r["n_gold"] for r in rs)
        by_job: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            by_job[r["job_id"]].append(r["n_matched"] / r["n_gold"])
        widest = max(max(v) - min(v) for v in by_job.values())
        lines.append(
            f"| {name} | {len(rs)} | {recall:.0%} | widest: {widest:.0%} | "
            f"{statistics.fmean(r['n_extracted'] for r in rs):.1f} | "
            f"{statistics.fmean(r['n_extracted'] - r['n_matched'] for r in rs):.1f} | "
            f"{sum(r['error'] is not None for r in rs)} |"
        )
    llm = [r for r in records if r["extractor"] == "llm"]
    if llm:
        missed = Counter(req for r in llm for req in r["missed"])
        n_runs = Counter(r["job_id"] for r in llm)
        worst = [(req, n) for req, n in missed.most_common() if n > 0][:10]
        if worst:
            lines += ["", "Gold requirements the LLM extractor missed most often:", ""]
            lines += [f"- {req}: {n} of {n_runs[req.split('-')[0]]} runs" for req, n in worst]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- report


def _ci(t: tuple[float, float, float], pct: bool = True) -> str:
    mean, lo, hi = t
    if mean != mean:  # NaN
        return "-"
    if pct:
        return f"{mean:.1%} [{lo:.1%}, {hi:.1%}]"
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _diff(t: tuple[float, float, float, int]) -> str:
    mean, lo, hi, n = t
    if n == 0:
        return "-"
    star = " *" if lo > 0 or hi < 0 else ""
    return f"{mean:+.1%} [{lo:+.1%}, {hi:+.1%}]{star} (n={n})"


def to_markdown(summary: dict[str, dict], n_gold: int, n_jobs: int, mode: str) -> str:
    configs = [c for c in CONFIGS if c in summary]
    source = (
        "the gold requirements (extraction is evaluated separately)"
        if mode == "gold"
        else "the requirements each run extracted (unmatched gold is not scored)"
    )
    lines = [
        "# End-to-end evaluation\n",
        f"{n_gold} gold requirements over {n_jobs} postings. Assessment runs on {source}. "
        "Each metric is computed per requirement (mean over its successful runs) and then "
        "averaged over requirements; intervals are 95% bootstrap intervals over requirements. "
        "Requirements of one posting are not independent, so the intervals are somewhat "
        "optimistic.\n",
        "## Verdicts\n",
        "| configuration | failed runs | accuracy | always-met, same requirements | kappa "
        "| severe errors | recall met / partial / missing | unstable requirements |",
        "|---|---:|---|---|---:|---:|---|---:|",
    ]
    for c in configs:
        s = summary[c]
        rec = " / ".join(f"{a}/{b}" for a, b in s["recall_by_label"].values())
        unstable, n = s["unstable_requirements"]
        failed_note = f"{s['failed_runs']}/{s['runs']}"
        if s["critic_skipped_runs"]:
            failed_note += f" (+{s['critic_skipped_runs']} without critic)"
        lines.append(
            f"| {c} | {failed_note} | {_ci(s['accuracy'])} | {_ci(s['always_met'])} | "
            f"{s['kappa']:.2f} | {s['severe_errors']} | {rec} | {unstable}/{n} |"
        )
    lines += [
        "",
        "Severe errors: met labelled missing or the reverse. Unstable: requirements whose "
        "verdict differs between repetitions. A run whose critic failed still counts as a "
        "run of its configuration, but is listed as without critic.\n",
        "## Citations\n",
        "| configuration | precision (per requirement) | precision (all quotes) | evidence "
        "found | quotes per verdict | quotes on unmatched requirements |",
        "|---|---|---:|---|---:|---:|",
    ]
    for c in configs:
        s = summary[c]
        micro = s["citation_precision_micro"]
        lines.append(
            f"| {c} | {_ci(s['citation_precision'])} | "
            f"{'-' if micro is None else f'{micro:.1%}'} | {_ci(s['evidence_found'])} | "
            f"{s['quotes_per_verdict']:.2f} | {s['unmatched_quotes']} |"
        )
    lines += [
        "",
        "Precision: share of cited quotes that match an acceptable quote of the gold. It is "
        "a lower bound until the acceptable quotes are labelled exhaustively. Evidence found: "
        "share of met/partial requirements where at least one acceptable quote was cited.\n",
        "## Paired comparisons\n",
        "Per-requirement difference, A minus B, on requirements both scored. `*`: the 95% "
        "interval excludes zero.\n",
        "| A | B | accuracy | citation precision |",
        "|---|---|---|---|",
    ]
    for c in configs:
        reqs = summary[c]["per_requirement"]
        vs_always = _diff(paired(reqs, reqs, "accuracy", "always_met"))
        lines.append(f"| {c} | always met | {vs_always} | - |")
    for i, a in enumerate(configs):
        for b in configs[i + 1 :]:
            ra, rb = summary[a]["per_requirement"], summary[b]["per_requirement"]
            lines.append(
                f"| {a} | {b} | {_diff(paired(ra, rb, 'accuracy'))} | "
                f"{_diff(paired(ra, rb, 'precision'))} |"
            )
    lines += [
        "",
        "## Cost\n",
        "| configuration | latency s/job | tokens/job | cost USD |",
        "|---|---:|---:|---:|",
    ]
    for c in configs:
        s = summary[c]
        cost = "not measured (no price set)" if s["cost_usd"] is None else f"{s['cost_usd']:.4f}"
        lines.append(f"| {c} | {s['latency_s']:.1f} | {s['tokens_per_job']:.0f} | {cost} |")
    return "\n".join(lines) + "\n"


def _jsonable(summary: dict[str, dict]) -> dict:
    return {
        c: {k: v for k, v in s.items() if k != "per_requirement"}
        | {
            "per_requirement": {
                req: {k: v for k, v in d.items() if k != "statuses"} | {"statuses": d["statuses"]}
                for req, d in s["per_requirement"].items()
            }
        }
        for c, s in summary.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vagamatch e2e")
    parser.add_argument("--cv", required=True, help="CV file (.pdf, .md or .txt)")
    parser.add_argument("--data", default="data/eval/e2e", help="Gold labels and postings")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per configuration")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument(
        "--requirements",
        choices=("gold", "extracted"),
        default="gold",
        help="gold: assess the labelled requirements (compares assessors and critics fairly); "
        "extracted: run the whole pipeline",
    )
    parser.add_argument(
        "--extract-reps", type=int, default=None, help="LLM extraction runs (default: --reps)"
    )
    parser.add_argument("--skip-extraction", action="store_true", help="Skip the extraction part")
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

    if not args.skip_extraction:
        records = evaluate_extraction(
            jobs, gold_by_job, base, embedder, args.extract_reps or args.reps
        )
        (out_dir / "extraction.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
        )
        report_extraction = extraction_markdown(records)
    else:
        report_extraction = ""

    use_gold = args.requirements == "gold"
    runs: list[dict] = []
    with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as raw:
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
                        use_gold,
                    )
                    runs.append(run)
                    raw.write(json.dumps(run, ensure_ascii=False) + "\n")
                    raw.flush()
                    correct = sum(i["system"] == i["gold"] for i in run["items"])
                    quotes = [q for i in run["items"] for q in i["relevant"]]
                    print(
                        f"rep {rep} {config:18s} {job_id}: {correct}/{run['n_gold']} verdicts, "
                        f"{sum(quotes)}/{len(quotes)} relevant quotes, "
                        f"{run['latency_ms'] / 1000:.1f} s, mode={run['mode']}"
                        + (" (critic skipped)" if run["critic_skipped"] else ""),
                        flush=True,
                    )

    summary = summarize(runs)
    report = to_markdown(summary, len(gold), len(jobs), args.requirements)
    if report_extraction:
        report += "\n" + report_extraction
    (out_dir / "e2e_eval.md").write_text(report, encoding="utf-8")
    (out_dir / "e2e_eval.json").write_text(
        json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
