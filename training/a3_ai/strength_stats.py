"""Shared statistics for the paired model-vs-heuristic strength comparison.

The strength benchmark is *paired*: for every game the model and the heuristic
baseline play the same deck with the same seat under test. Every statistic
here therefore has to resample games jointly - comparing two independently
sampled win rates would discard the pairing and report a wider interval for
the same quantity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def sign_test(better: int, worse: int) -> tuple[int, int, float]:
    """Two-sided exact sign test over the paired per-game outcomes.

    Returns ``(n, k, p_value)`` where ``n`` is the number of non-tied games
    and ``k`` is the smaller of the two win counts.
    """

    n = better + worse
    if n == 0:
        return 0, 0, 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, index) for index in range(k + 1))
    return n, k, min(1.0, 2 * tail / (2 ** n))


def paired_bootstrap_ci(
    model_ranks: Sequence[int],
    baseline_ranks: Sequence[int],
    *,
    iterations: int = 20000,
    seed: int = 12345,
    block: int = 2000,
) -> tuple[float, float]:
    """Percentile CI for the win-rate delta, resampling games jointly.

    Each bootstrap iteration draws one set of game indices and applies it to
    *both* sides, which is what makes the interval reflect the paired design.
    """

    if len(model_ranks) != len(baseline_ranks):
        raise ValueError("model and baseline rank lists must have equal length")

    games = len(model_ranks)
    if games == 0:
        raise ValueError("at least one game is required")

    model_wins = np.array(
        [1.0 if rank == 1 else 0.0 for rank in model_ranks], dtype=np.float64
    )
    baseline_wins = np.array(
        [1.0 if rank == 1 else 0.0 for rank in baseline_ranks], dtype=np.float64
    )

    rng = np.random.default_rng(seed)
    diffs = np.empty(iterations, dtype=np.float64)
    for start in range(0, iterations, block):
        stop = min(start + block, iterations)
        indices = rng.integers(0, games, size=(stop - start, games))
        diffs[start:stop] = (
            model_wins[indices].mean(axis=1) - baseline_wins[indices].mean(axis=1)
        )

    diffs.sort()
    low = diffs[int(0.025 * iterations)]
    high = diffs[int(0.975 * iterations)]
    return float(low), float(high)


def paired_rank_summary(
    model_ranks: Sequence[int],
    baseline_ranks: Sequence[int],
) -> dict[str, int]:
    """Count the paired per-game outcomes (lower rank is better)."""

    if len(model_ranks) != len(baseline_ranks):
        raise ValueError("model and baseline rank lists must have equal length")

    better = sum(1 for m, b in zip(model_ranks, baseline_ranks) if m < b)
    worse = sum(1 for m, b in zip(model_ranks, baseline_ranks) if m > b)
    return {
        "better": better,
        "worse": worse,
        "tie": len(model_ranks) - better - worse,
    }
