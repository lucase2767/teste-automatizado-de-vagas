"""Recalcula a concordancia entre rotuladores e grava reports/labeling/concordancia.md.

    python scripts/agreement.py --answers reports/labeling/sample100_blind-awnsers.jsonl

Compara as respostas humanas da amostra cega com os rotulos da IA e com um proxy do
gabarito (citacao aceita por algum requisito gold da mesma vaga). O proxy e fraco: uma
citacao relevante para um requisito extraido que nao esta no gold conta como irrelevante.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

LABELING = Path("reports/labeling")
GOLD = Path("data/eval/e2e/gold.jsonl")
OUTPUT = LABELING / "concordancia.md"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def gold_relevant(quote: str, job_id: str, gold: list[dict]) -> bool:
    """True when the quote is accepted by some gold requirement of the same posting."""
    target = normalize(quote)
    for row in gold:
        if row["job_id"] != job_id:
            continue
        for accepted in row["acceptable_quotes"]:
            a = normalize(accepted)
            if a and (a in target or target in a):
                return True
    return False


def cohen_kappa(pairs: list[tuple[str, str]]) -> tuple[float, float]:
    """Observed agreement and Cohen's kappa."""
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    labels = {x for pair in pairs for x in pair}
    expected = 0.0
    for label in labels:
        pa = sum(a == label for a, _ in pairs) / n
        pb = sum(b == label for _, b in pairs) / n
        expected += pa * pb
    kappa = 1.0 if expected == 1 else (observed - expected) / (1 - expected)
    return observed, kappa


def code_version() -> str:
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src", "tests", "scripts"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return f"{head or 'sem git'}{' (com alteracoes nao commitadas)' if dirty else ''}"


def build_report(answers_path: Path) -> str:
    answers = {r["sample_id"]: r["label"] for r in read_jsonl(answers_path)}
    mapping = json.loads((LABELING / "sample100_private_mapping.json").read_text(encoding="utf-8"))
    queue = {r["item"]: r for r in read_jsonl(LABELING / "queue.jsonl")}
    key = {
        k["item"]: k["job_id"]
        for k in json.loads((LABELING / "key.json").read_text(encoding="utf-8"))
    }
    gold = read_jsonl(GOLD)

    rows = []
    for sid, info in mapping.items():
        item = info["item"]
        proxy = (
            "relevante" if gold_relevant(queue[item]["quote"], key[item], gold) else "irrelevante"
        )
        rows.append((answers[sid], proxy, info["ai_label"]))

    human_vs_ai = cohen_kappa([(h, a) for h, _, a in rows])
    human_vs_gold = cohen_kappa([(h, g) for h, g, _ in rows])
    ai_vs_gold = cohen_kappa([(a, g) for _, g, a in rows])
    confusion = Counter((h, a) for h, _, a in rows)

    lines = [
        "# Concordancia de rotulagem (amostra de 100 pares)",
        "",
        f"Atualizado em: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Versao do codigo: {code_version()}",
        f"Respostas: {answers_path.name} ({len(rows)} itens)",
        "",
        "Rotulo humano e preliminar: sera refeito em outro arquivo. "
        "Este relatorio cobre so o arquivo acima.",
        "",
        "| comparacao | acordo | kappa |",
        "|---|---:|---:|",
        f"| humano x IA | {human_vs_ai[0]:.0%} | {human_vs_ai[1]:.2f} |",
        f"| humano x gabarito (proxy) | {human_vs_gold[0]:.0%} | {human_vs_gold[1]:.2f} |",
        f"| IA x gabarito (proxy) | {ai_vs_gold[0]:.0%} | {ai_vs_gold[1]:.2f} |",
        "",
        "Matriz humano x IA (linha: humano; coluna: IA):",
        "",
        "| humano \\ IA | relevante | irrelevante |",
        "|---|---:|---:|",
        f"| relevante | {confusion[('relevante', 'relevante')]} "
        f"| {confusion[('relevante', 'irrelevante')]} |",
        f"| irrelevante | {confusion[('irrelevante', 'relevante')]} "
        f"| {confusion[('irrelevante', 'irrelevante')]} |",
        "",
        "Limitacoes: o gabarito-proxy trata como irrelevante qualquer citacao fora das "
        "acceptable_quotes do gold, inclusive as de requisitos extraidos sem par no gold.",
        "Teto humano ainda nao medido: exige um segundo rotulador sobre os mesmos itens.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agreement")
    parser.add_argument("--answers", required=True, type=Path, help="Respostas humanas (jsonl)")
    args = parser.parse_args(argv)
    OUTPUT.write_text(build_report(args.answers), encoding="utf-8")
    print(f"gravado: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
