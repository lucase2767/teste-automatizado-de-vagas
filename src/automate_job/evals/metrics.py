"""Ranking metrics. Each ranked item is the set of gold-span indices that chunk covers."""

from __future__ import annotations

import math
import random


def hit_at_k(ranked: list[set[int]], k: int) -> float:
    """1.0 if any of the top-k chunks covers a gold span."""
    return 1.0 if any(ranked[:k]) else 0.0


def recall_at_k(ranked: list[set[int]], n_gold: int, k: int) -> float:
    """Fraction of gold spans covered by the top-k chunks."""
    if n_gold == 0:
        return 0.0
    covered: set[int] = set().union(*ranked[:k]) if ranked[:k] else set()
    return len(covered) / n_gold


def reciprocal_rank(ranked: list[set[int]]) -> float:
    """1 / rank of the first chunk that covers a gold span, 0.0 if none does."""
    for rank, covered in enumerate(ranked, start=1):
        if covered:
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def random_reciprocal_rank(n_items: int, n_relevant: int) -> float:
    """Expected reciprocal rank of a uniformly random ranking.

    With few chunks per CV a random ranking already scores well, so every MRR in the report
    has to be read against this number.
    """
    if n_relevant <= 0 or n_items <= 0:
        return 0.0
    total = math.comb(n_items, n_relevant)
    return sum(
        math.comb(n_items - k, n_relevant - 1) / total / k
        for k in range(1, n_items - n_relevant + 2)
    )


def bootstrap_ci(
    values: list[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of per-case scores."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    lo = means[int(alpha / 2 * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return lo, hi
