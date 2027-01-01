"""Compare two strength runs that used the same game plan.

Both runs play against the same heuristic baseline with the same seeds, so the
per-game outcomes line up and can be compared with a paired bootstrap: the
difference of the two win rates over the same games.

Example:
    python training/scripts/compare_strength_pair.py \
        --a training/strength/m2sys_seed11.json ... \
        --b training/strength/final_v4s6_seed11.json ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.strength_stats import (  # noqa: E402
    paired_bootstrap_ci,
    paired_rank_summary,
    sign_test,
)


def load_runs(paths: list[str]) -> tuple[list[int], list[int]]:
    """Return (model ranks, baseline ranks) pooled over the given files."""

    model_ranks: list[int] = []
    baseline_ranks: list[int] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        model_ranks.extend(int(rank) for rank in payload["model"]["ranks"])
        baseline_ranks.extend(int(rank) for rank in payload["baseline"]["ranks"])
    if len(model_ranks) != len(baseline_ranks):
        raise SystemExit("model and baseline game counts differ")
    return model_ranks, baseline_ranks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", nargs="+", required=True, help="run A result files")
    parser.add_argument("--b", nargs="+", required=True, help="run B result files")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    args = parser.parse_args()

    ranks_a, _ = load_runs(args.a)
    ranks_b, _ = load_runs(args.b)
    if len(ranks_a) != len(ranks_b):
        raise SystemExit(
            f"game counts differ: A={len(ranks_a)} B={len(ranks_b)}; "
            "the two runs must use the same plan"
        )

    games = len(ranks_a)
    wins_a = sum(1 for rank in ranks_a if rank == 1)
    wins_b = sum(1 for rank in ranks_b if rank == 1)

    print(f"games={games}")
    print(
        f"{args.label_a}: win_rate={wins_a / games:.3f} "
        f"avg_rank={sum(ranks_a) / games:.3f}"
    )
    print(
        f"{args.label_b}: win_rate={wins_b / games:.3f} "
        f"avg_rank={sum(ranks_b) / games:.3f}"
    )

    outcome = paired_rank_summary(ranks_a, ranks_b)
    better, worse, tie = outcome["better"], outcome["worse"], outcome["tie"]
    n, k, p_value = sign_test(better, worse)
    print("\n=== paired ranks (lower is better) ===")
    print(f"A better {better} / tie {tie} / B better {worse}")
    print(f"sign test: n={n} k={k} two-sided p={p_value:.4f}")

    low, high = paired_bootstrap_ci(ranks_a, ranks_b)
    delta = (wins_a - wins_b) / games
    print(f"\nwin_rate delta (A - B) = {delta:+.4f}")
    print(f"paired bootstrap 95% CI: [{low:+.4f}, {high:+.4f}]")
    print(
        "avg rank delta (B - A) = "
        f"{sum(b - a for a, b in zip(ranks_a, ranks_b)) / games:+.3f}"
    )

    if high < 0:
        verdict = "A is WEAKER than B (CI excludes 0)"
    elif low > 0:
        verdict = "A is STRONGER than B (CI excludes 0)"
    else:
        verdict = "no significant difference (CI includes 0)"
    print(f"\nverdict: {verdict}")


if __name__ == "__main__":
    main()
