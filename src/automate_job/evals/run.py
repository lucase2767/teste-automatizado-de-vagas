"""Retrieval evaluation: chunking strategy x retriever x embedder, plus three ablations.

    python -m automate_job.evals.run        # offline: BM25 and the hashing baseline

With EMBED_BASE_URL and EMBED_MODEL set (environment or .env), the same grid also runs with
that embedding model, and the report adds paired comparisons that answer three questions:
does the model beat the lexical baseline, does the section heading help, and does stripping
requirement boilerplate from the query help.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import httpx

from ..chunking import CHUNKERS, chunk_document
from ..config import load_settings
from ..embeddings import ApiEmbedder, Embedder, HashingEmbedder
from ..retrieval import build_retriever
from ..text import clean_query
from .dataset import Case, covered_gold, load_cases, load_cvs
from .metrics import (
    bootstrap_ci,
    hit_at_k,
    mean,
    random_reciprocal_rank,
    reciprocal_rank,
)

PAIRS = ("pt->pt", "en->en", "en->pt", "pt->en")

# Chunkers that attach the section heading to each chunk. They are also evaluated without it.
HEADED_CHUNKERS = ("section", "bullet")
NO_HEADING = " (no heading)"

# Context budget for the chunk-size-independent metric: is the evidence inside the first
# `BUDGET_CHARS` characters of retrieved text? hit@k favours big chunks (k big chunks can be
# most of a CV); a fixed character budget compares strategies on what the generator is given.
BUDGET_CHARS = 600


def hit_within_budget(hits: list, ranked: list[set[int]], budget: int = BUDGET_CHARS) -> float:
    used = 0
    for position, (hit, covered) in enumerate(zip(hits, ranked, strict=True)):
        used += len(hit.chunk.text)
        if position > 0 and used > budget:
            return 0.0
        if covered:
            return 1.0
    return 0.0


def evaluate(
    cases: list[Case],
    cvs: dict[str, str],
    chunker: str,
    retriever_name: str,
    embedder: Embedder,
    use_heading: bool = True,
    clean_queries: bool = False,
) -> dict:
    retrievers = {}
    chunk_counts, chunk_lengths = [], []
    for cv_id, text in cvs.items():
        chunks = chunk_document(cv_id, text, chunker)
        if not use_heading:
            chunks = [c.model_copy(update={"heading": ""}) for c in chunks]
        retriever = build_retriever(retriever_name, embedder)
        retriever.index(chunks)
        retrievers[cv_id] = (retriever, len(chunks))
        chunk_counts.append(len(chunks))
        chunk_lengths += [len(c.text) for c in chunks]

    rows = []
    for case in cases:
        retriever, size = retrievers[case.cv_id]
        query = clean_query(case.query) if clean_queries else case.query
        hits = retriever.search(query, size)
        ranked = [covered_gold(hit.chunk, case.gold) for hit in hits]
        rows.append(
            {
                "id": case.id,
                "pair": case.pair,
                "query": query,
                "rank": next((i for i, c in enumerate(ranked, start=1) if c), 0),
                "top1": " ".join(hits[0].chunk.index_text.split())[:110] if hits else "",
                "hit@1": hit_at_k(ranked, 1),
                "hit@3": hit_at_k(ranked, 3),
                "hit@budget": hit_within_budget(hits, ranked),
                "rr": reciprocal_rank(ranked),
                "random_rr": random_reciprocal_rank(len(ranked), sum(bool(c) for c in ranked)),
            }
        )

    by_pair: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_pair[row["pair"]].append(row)
    return {
        "chunker": chunker if use_heading else chunker + NO_HEADING,
        "retriever": retriever_name,
        "embedder": embedder.name if retriever_name != "bm25" else "-",
        "queries": "clean" if clean_queries else "raw",
        "n": len(rows),
        "avg_chunks_per_cv": round(mean(chunk_counts), 1),
        "avg_chunk_chars": round(mean(chunk_lengths)),
        "hit@1": round(mean([r["hit@1"] for r in rows]), 3),
        "hit@3": round(mean([r["hit@3"] for r in rows]), 3),
        "hit@budget": round(mean([r["hit@budget"] for r in rows]), 3),
        "mrr": round(mean([r["rr"] for r in rows]), 3),
        "mrr_ci95": [round(x, 3) for x in bootstrap_ci([r["rr"] for r in rows])],
        "random_mrr": round(mean([r["random_rr"] for r in rows]), 3),
        "mrr_by_pair": {p: round(mean([r["rr"] for r in by_pair[p]]), 3) for p in PAIRS},
        "n_by_pair": {p: len(by_pair[p]) for p in PAIRS},
        "cases": rows,
    }


def to_markdown(results: list[dict]) -> str:
    budget = f"hit@{BUDGET_CHARS}c"
    lines = [
        f"| chunker | retriever | embedder | chunks/CV | chars/chunk | {budget} | hit@1 | hit@3 "
        "| MRR [95% CI] | random MRR | "
        + " | ".join(f"MRR {p}" for p in PAIRS)
        + " |\n|---|---|---|---:|---:|---:|---:|---:|---|---:|"
        + "---:|" * len(PAIRS)
    ]
    for r in sorted(results, key=lambda r: (r["hit@budget"], r["mrr"]), reverse=True):
        lines.append(
            f"| {r['chunker']} | {r['retriever']} | {r['embedder']} | {r['avg_chunks_per_cv']} | "
            f"{r['avg_chunk_chars']} | {r['hit@budget']:.3f} | {r['hit@1']:.3f} | "
            f"{r['hit@3']:.3f} | {r['mrr']:.3f} "
            f"[{r['mrr_ci95'][0]:.2f}, {r['mrr_ci95'][1]:.2f}] | {r['random_mrr']:.3f} | "
            + " | ".join(f"{r['mrr_by_pair'][p]:.3f}" for p in PAIRS)
            + " |"
        )
    return "\n".join(lines)


def paired_table(comparisons: list[tuple[str, dict, dict]], a_name: str, b_name: str) -> str:
    """Per-case difference (A minus B) for systems that ranked the same cases.

    The difference is bootstrapped per case, which is far more sensitive than comparing two
    overlapping confidence intervals. `*` marks a 95% interval that excludes zero.
    """
    budget = f"hit@{BUDGET_CHARS}c"
    lines = [
        f"| setup | MRR {a_name} | MRR {b_name} | MRR difference [95% CI] | {budget} difference "
        "[95% CI] | "
        + " | ".join(f"MRR diff {p}" for p in PAIRS)
        + " |\n|---|---:|---:|---|---|"
        + "---:|" * len(PAIRS)
    ]

    def cell(diffs: list[float]) -> str:
        lo, hi = bootstrap_ci(diffs)
        star = "" if lo <= 0 <= hi else " *"
        return f"{mean(diffs):+.3f} [{lo:+.2f}, {hi:+.2f}]{star}"

    for label, a, b in comparisons:
        base = {c["id"]: c for c in b["cases"]}
        rr = [(c["pair"], c["rr"] - base[c["id"]]["rr"]) for c in a["cases"]]
        hb = [c["hit@budget"] - base[c["id"]]["hit@budget"] for c in a["cases"]]
        by_pair = " | ".join(f"{mean([d for p, d in rr if p == pair]):+.3f}" for pair in PAIRS)
        lines.append(
            f"| {label} | {a['mrr']:.3f} | {b['mrr']:.3f} | {cell([d for _, d in rr])} | "
            f"{cell(hb)} | {by_pair} |"
        )
    return "\n".join(lines)


def error_report(results: list[dict], model: str) -> str:
    """Cases where no gold chunk was ranked first, for each dense configuration of `model`."""
    parts = ["# Retrieval errors\n"]
    for r in results:
        if r["retriever"] != "dense" or r["embedder"] != model:
            continue
        wrong = [c for c in r["cases"] if c["rank"] != 1]
        title = f"{r['chunker']} / dense / {model} / {r['queries']} queries"
        parts.append(f"## {title}: {len(wrong)} of {r['n']} not at rank 1\n")
        parts.append("| case | pair | gold rank | query | ranked first instead |")
        parts.append("|---|---|---:|---|---|")
        parts += [
            f"| {c['id']} | {c['pair']} | {c['rank'] or '-'} | {c['query']} | {c['top1']} |"
            for c in wrong
        ]
        parts.append("")
    return "\n".join(parts)


def run_grid(cases: list[Case], cvs: dict[str, str], embedders: list[Embedder]) -> dict:
    """Main grid plus ablations. Returns results keyed for the report sections."""
    main, dense = [], {}
    variants = [(c, True) for c in CHUNKERS] + [(c, False) for c in HEADED_CHUNKERS]
    for chunker, use_heading in variants:
        if use_heading:
            main.append(evaluate(cases, cvs, chunker, "bm25", embedders[0]))
        for embedder in embedders:
            for clean in (False, True):
                result = evaluate(cases, cvs, chunker, "dense", embedder, use_heading, clean)
                dense[(result["chunker"], embedder.name, clean)] = result
                if not clean:
                    main.append(result)
            if use_heading:
                main.append(evaluate(cases, cvs, chunker, "hybrid", embedder))
    return {"main": main, "dense": dense}


def build_report(grid: dict, embedders: list[Embedder], n_cases: int, n_cvs: int) -> str:
    main, dense = grid["main"], grid["dense"]
    labels = list(dict.fromkeys(key[0] for key in dense))
    n_pairs = main[0]["n_by_pair"]
    report = (
        f"# Retrieval evaluation\n\n{n_cases} cases over {n_cvs} CVs "
        f"({', '.join(f'{p}: {n}' for p, n in n_pairs.items())}). Search runs inside the case's "
        f"CV. `hit@{BUDGET_CHARS}c`: an accepted evidence chunk is within the first "
        f"{BUDGET_CHARS} characters of retrieved text, which compares chunkers at an equal "
        f"context budget. Sorted by it, then MRR.\n\n" + to_markdown(main) + "\n"
    )
    baseline = embedders[0].name
    for embedder in embedders[1:]:
        name = embedder.name
        report += (
            f"\n## Does {name} beat the {baseline} baseline?\n\n"
            "Dense retrieval on identical chunks, raw queries.\n\n"
            + paired_table(
                [(lb, dense[(lb, name, False)], dense[(lb, baseline, False)]) for lb in labels],
                name,
                baseline,
            )
            + "\n"
        )
    for embedder in embedders:
        name = embedder.name
        report += (
            f"\n## Does the section heading help? ({name}, dense)\n\n"
            + paired_table(
                [
                    (c, dense[(c, name, False)], dense[(c + NO_HEADING, name, False)])
                    for c in HEADED_CHUNKERS
                ],
                "with heading",
                "without",
            )
            + f"\n\n## Does cleaning the query help? ({name}, dense)\n\n"
            'Clean queries drop requirement boilerplate such as "experience with".\n\n'
            + paired_table(
                [(lb, dense[(lb, name, True)], dense[(lb, name, False)]) for lb in labels],
                "clean",
                "raw",
            )
            + "\n"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automate_job eval")
    parser.add_argument("--data", default="data/eval", help="Evaluation data directory")
    parser.add_argument("--out", default="reports", help="Where to write the report")
    parser.add_argument("--check", action="store_true", help="Validate the dataset and exit")
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    cvs = load_cvs(data_dir)
    cases = load_cases(data_dir, cvs)
    if args.check:
        print(f"Dataset OK: {len(cases)} cases over {len(cvs)} CVs.")
        return 0

    settings = load_settings()
    embedders: list[Embedder] = [HashingEmbedder()]
    if settings.embed_base_url and settings.embed_model:
        embedders.append(
            ApiEmbedder(settings.embed_base_url, settings.embed_model, settings.llm_api_key)
        )
        print(f"Embedding model: {settings.embed_model} at {settings.embed_base_url}\n")
    else:
        print(
            "NOTE: no embedding model configured, running the offline baselines only. "
            "Set EMBED_BASE_URL and EMBED_MODEL (environment or .env) to add a real model.\n"
        )

    try:
        grid = run_grid(cases, cvs, embedders)
    except httpx.HTTPError as exc:
        print(
            f"ERROR: the embedding endpoint {settings.embed_base_url} failed: {exc!r}\n"
            f"Check that the server is running and that the model {settings.embed_model!r} "
            "is available (for Ollama: `ollama pull <model>`)."
        )
        return 1

    report = build_report(grid, embedders, len(cases), len(cvs))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    everything = grid["main"] + [r for key, r in grid["dense"].items() if key[2]]
    (out_dir / "retrieval_eval.json").write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k != "cases"} for r in everything],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if len(embedders) > 1:
        errors_path = out_dir / "retrieval_errors.md"
        errors_path.write_text(
            error_report(list(grid["dense"].values()), embedders[-1].name), encoding="utf-8"
        )
        report += f"\nPer-case errors: {errors_path}\n"
    (out_dir / "retrieval_eval.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
