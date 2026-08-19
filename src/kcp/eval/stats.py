"""Bootstrap CIs, McNemar, Holm correction (A-B4)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


def bootstrap_ci(
    values: Sequence[float | int | bool],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean of ``values``."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    mean = sum(xs) / n
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        draw = [xs[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(draw) / n)
    samples.sort()
    lo_i = int(math.floor(alpha / 2 * n_resamples))
    hi_i = int(math.ceil((1 - alpha / 2) * n_resamples)) - 1
    hi_i = min(max(hi_i, 0), n_resamples - 1)
    return {
        "mean": mean,
        "low": samples[lo_i],
        "high": samples[hi_i],
        "n": float(n),
    }


def mcnemar_exact(
    n01: int,
    n10: int,
) -> dict[str, float]:
    """
    Exact McNemar test on discordant pairs.

    ``n01``: mode A wrong, mode B correct; ``n10``: A correct, B wrong.
    Two-sided p-value via binomial mid-p approximation / exact sum.
    """
    n = n01 + n10
    if n == 0:
        return {"n01": 0.0, "n10": 0.0, "p_value": 1.0, "stat": 0.0}
    # Exact two-sided: sum of binomial probabilities as extreme as observed.
    k = min(n01, n10)
    # P(X <= k) * 2 with continuity; use scipy-free binomial CDF.
    p = 0.0
    # binom(n, i) * 0.5**n
    coeff = 1.0
    for i in range(0, n + 1):
        if i > 0:
            coeff *= (n - i + 1) / i
        prob = coeff * (0.5**n)
        if i <= k or i >= n - k:
            p += prob
    p = min(1.0, p)
    stat = (abs(n01 - n10) - 1) ** 2 / n if n else 0.0
    return {"n01": float(n01), "n10": float(n10), "p_value": p, "stat": stat}


def holm_correct(p_values: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        adj = min(1.0, p_values[idx] * factor)
        running = max(running, adj)
        adjusted[idx] = running
    return adjusted


def paired_mode_comparison(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    *,
    id_key: str = "task_id",
) -> dict[str, Any]:
    """McNemar over shared task ids (correctness)."""
    a_map = {str(r.get(id_key)): bool(r.get("correct")) for r in records_a}
    b_map = {str(r.get(id_key)): bool(r.get("correct")) for r in records_b}
    shared = sorted(set(a_map) & set(b_map))
    n01 = n10 = 0
    for tid in shared:
        if not a_map[tid] and b_map[tid]:
            n01 += 1
        elif a_map[tid] and not b_map[tid]:
            n10 += 1
    out = mcnemar_exact(n01, n10)
    out["n_shared"] = float(len(shared))
    return out
