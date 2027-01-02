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


VERDICT_STRONGER = "stronger"
VERDICT_WEAKER = "weaker"
VERDICT_TIE = "tie"


def report_paired(
    model_ranks: Sequence[int],
    baseline_ranks: Sequence[int],
) -> dict[str, object]:
    """Pool every paired statistic into one report.

    The three drivers that compare two runs (``compare_models.py``,
    ``compare_strength_pair.py``, ``summarize_strength_runs.py``) all used to
    recompute the same numbers and the same three-way verdict by hand. Keeping
    the computation in one place is what guarantees that "the model is only
    declared stronger when the lower CI bound is above zero" holds everywhere.
    """

    if len(model_ranks) != len(baseline_ranks):
        raise ValueError("model and baseline rank lists must have equal length")
    games = len(model_ranks)
    if games == 0:
        raise ValueError("at least one game is required")

    wins_model = sum(1 for rank in model_ranks if rank == 1)
    wins_baseline = sum(1 for rank in baseline_ranks if rank == 1)

    outcome = paired_rank_summary(model_ranks, baseline_ranks)
    better = int(outcome["better"])
    worse = int(outcome["worse"])
    tie = int(outcome["tie"])
    sign_n, sign_k, sign_p = sign_test(better, worse)

    low, high = paired_bootstrap_ci(model_ranks, baseline_ranks)
    if high < 0:
        verdict = VERDICT_WEAKER
    elif low > 0:
        verdict = VERDICT_STRONGER
    else:
        verdict = VERDICT_TIE

    return {
        "games": games,
        "wins_model": wins_model,
        "wins_baseline": wins_baseline,
        "win_rate_model": wins_model / games,
        "win_rate_baseline": wins_baseline / games,
        "top2_rate_model": sum(1 for rank in model_ranks if rank <= 2) / games,
        "top2_rate_baseline": sum(1 for rank in baseline_ranks if rank <= 2) / games,
        "avg_rank_model": sum(model_ranks) / games,
        "avg_rank_baseline": sum(baseline_ranks) / games,
        "better": better,
        "worse": worse,
        "tie": tie,
        "sign_n": sign_n,
        "sign_k": sign_k,
        "sign_p": sign_p,
        "delta": (wins_model - wins_baseline) / games,
        "ci_low": low,
        "ci_high": high,
        "avg_rank_delta": sum(b - m for m, b in zip(model_ranks, baseline_ranks)) / games,
        "verdict": verdict,
    }


def verdict_text(
    report: dict[str, object],
    label_model: str = "model",
    label_baseline: str = "baseline",
) -> str:
    """Human readable one-liner for the three-way verdict."""

    verdict = report["verdict"]
    if verdict == VERDICT_STRONGER:
        return f"{label_model} is STRONGER than {label_baseline} (CI excludes 0)"
    if verdict == VERDICT_WEAKER:
        return f"{label_model} is WEAKER than {label_baseline} (CI excludes 0)"
    return "no significant difference (CI includes 0)"


def print_paired_report(
    report: dict[str, object],
    label_model: str = "model",
    label_baseline: str = "baseline",
) -> None:
    """Print the shared part of a paired comparison report."""

    print("\n=== paired ranks (lower is better) ===")
    print(
        f"{label_model} better {report['better']} / tie {report['tie']} / "
        f"{label_baseline} better {report['worse']}"
    )
    print(
        f"sign test: n={report['sign_n']} k={report['sign_k']} "
        f"two-sided p={float(report['sign_p']):.4f}"
    )
    print(
        f"\nwin_rate delta ({label_model} - {label_baseline}) = "
        f"{float(report['delta']):+.4f}"
    )
    print(
        "paired bootstrap 95% CI: "
        f"[{float(report['ci_low']):+.4f}, {float(report['ci_high']):+.4f}]"
    )
    print(
        f"avg rank delta ({label_baseline} - {label_model}) = "
        f"{float(report['avg_rank_delta']):+.3f}"
    )
    print(f"\nverdict: {verdict_text(report, label_model, label_baseline)}")
