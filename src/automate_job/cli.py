"""Command line: `automate_job analyze --job job.md --cv cv.pdf` and `automate_job eval`."""

from __future__ import annotations

import argparse
import sys

from .ingest import load_text
from .pipeline import Matcher
from .schemas import MatchReport, Status

_ICON = {Status.met: "[ok]     ", Status.partial: "[partial]", Status.missing: "[missing]"}


def render(report: MatchReport) -> str:
    by_id = {a.requirement_id: a for a in report.assessments}
    lines = [
        f"Score: {report.score}/100   mode: {report.mode}   language: {report.language}   "
        f"critic rounds: {report.critic_rounds}   {report.latency_ms:.0f} ms"
        + (f"   critic: {report.critic_model}" if report.critic_model else ""),
        "",
    ]
    for req in report.requirements:
        a = by_id[req.id]
        lines.append(f"{_ICON[a.status]} ({req.kind.value}) {req.text}")
        for e in a.evidence:
            lines.append(f'            "{e.quote}"  <- {e.chunk_id}')
    if report.critic_history:
        lines += ["", "Review history:"]
        for review in report.critic_history:
            lines.append(f"  Round {review.round} ({review.reviewer}):")
            for issue in review.issues:
                quote = f' "{issue.quote}"' if issue.quote else ""
                lines.append(
                    f"    - {issue.requirement_id} [{issue.kind.value}]{quote} {issue.problem}"
                )
            for rev in review.revisions:
                lines.append(
                    f"    -> {rev.requirement_id} revised: {rev.status_before.value} -> "
                    f"{rev.status_after.value}, quotes {len(rev.quotes_before)} -> "
                    f"{len(rev.quotes_after)}"
                )
    if report.removed_quotes:
        lines += ["", "Quotes removed by the critic as unrelated:"]
        lines += [f'  - {i.requirement_id}: "{i.quote}"' for i in report.removed_quotes]
    if report.suggestions:
        lines += ["", "Suggestions:"] + [f"  - {s}" for s in report.suggestions]
    if report.unresolved_issues:
        lines += ["", "Unresolved critic issues:"]
        lines += [
            f"  - {i.requirement_id} [{i.kind.value}] {i.problem}" for i in report.unresolved_issues
        ]
    if report.warnings:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in report.warnings]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automate_job")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Match one CV against one job posting.")
    analyze.add_argument("--job", required=True, help="Job posting (.md, .txt or .pdf)")
    analyze.add_argument("--cv", required=True, help="CV (.md, .txt or .pdf)")
    analyze.add_argument("--json", action="store_true", help="Print the full report as JSON")

    sub.add_parser("eval", help="Run the retrieval evaluation grid.", add_help=False)

    args, rest = parser.parse_known_args(argv)
    if args.command == "eval":
        from .evals.run import main as eval_main

        return eval_main(rest)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")

    report = Matcher().analyze(load_text(args.job), load_text(args.cv))
    print(report.model_dump_json(indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
