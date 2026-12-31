"""Aggregate every completed model-vs-heuristic run into one verdict."""

from __future__ import annotations

import math

# (label, games, model_wins, baseline_wins, model_better, tie, baseline_better)
RUNS = [
    ("seed 150, 40 games", 40, 17, 10, 14, 19, 7),
    ("seed 777, 160 games", 160, 40, 48, 42, 68, 50),
    ("seeds 11-55, 600 games", 600, 150, 198, 160, 234, 206),
]


def sign_test(better: int, worse: int) -> tuple[int, int, float]:
    n = better + worse
    if n == 0:
        return 0, 0, 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return n, k, min(1.0, 2 * tail / (2 ** n))


def bootstrap_ci(
    model_wins: int,
    baseline_wins: int,
    games: int,
    iterations: int = 50000,
) -> tuple[float, float]:
    import random

    rng = random.Random(20261231)
    diffs: list[float] = []
    for _ in range(iterations):
        model = sum(1 for _ in range(games) if rng.random() < model_wins / games)
        baseline = sum(
            1 for _ in range(games) if rng.random() < baseline_wins / games
        )
        diffs.append((model - baseline) / games)
    diffs.sort()
    return diffs[int(0.025 * iterations)], diffs[int(0.975 * iterations)]


print("=== per run ===")
for label, games, mw, bw, better, tie, worse in RUNS:
    print(
        f"{label:24s} model_win_rate={mw / games:.3f} "
        f"baseline_win_rate={bw / games:.3f} "
        f"delta={(mw - bw) / games:+.3f}"
    )

total_games = sum(run[1] for run in RUNS)
total_model_wins = sum(run[2] for run in RUNS)
total_baseline_wins = sum(run[3] for run in RUNS)
total_better = sum(run[4] for run in RUNS)
total_tie = sum(run[5] for run in RUNS)
total_worse = sum(run[6] for run in RUNS)

print("\n=== pooled ===")
print(f"games={total_games}")
print(
    f"model win_rate={total_model_wins / total_games:.4f} "
    f"({total_model_wins}/{total_games})"
)
print(
    f"baseline win_rate={total_baseline_wins / total_games:.4f} "
    f"({total_baseline_wins}/{total_games})"
)
print(f"chance level for a 4-player game = {0.25:.4f}")
print(
    f"win_rate delta (model - baseline) = "
    f"{(total_model_wins - total_baseline_wins) / total_games:+.4f}"
)

n, k, p_value = sign_test(total_better, total_worse)
print(
    f"\npaired ranks: model better {total_better} / tie {total_tie} / "
    f"baseline better {total_worse}"
)
print(f"sign test: n={n} k={k} two-sided p={p_value:.6f}")

low, high = bootstrap_ci(total_model_wins, total_baseline_wins, total_games)
print(f"bootstrap 95% CI on win_rate delta: [{low:+.4f}, {high:+.4f}]")
print(
    "verdict: "
    + (
        "model is WEAKER than the heuristic baseline (CI excludes 0)"
        if high < 0
        else "model is STRONGER than the heuristic baseline (CI excludes 0)"
        if low > 0
        else "no significant difference"
    )
)
