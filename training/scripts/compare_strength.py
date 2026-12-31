"""Compare a trained model against the heuristic baseline on paired games.

Both harnesses are run with the same seed, target and round count, so game i
in each run shares the same deck and the same seat under test:

    python training/scripts/compare_strength.py \
        --model-url http://127.0.0.1:8777/predict \
        --games 40 --target 5 --max-rounds 4 --seed 150

The model harness needs a running model server; start one with:

    python -m training.scripts.serve_model \
        --checkpoint training/runs/<run>/best.pt --port 8777
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def tsx_prefix() -> list[str]:
    npx = shutil.which("npx")
    if npx:
        return [npx, "tsx"]
    node = shutil.which("node")
    cli = PROJECT_ROOT / "node_modules" / "tsx" / "dist" / "cli.mjs"
    if node and cli.exists():
        return [node, str(cli)]
    raise SystemExit("neither npx nor node_modules/tsx was found")


def run_harness(script: str, args: list[str]) -> dict:
    command = [
        *tsx_prefix(),
        f"training/bridge/{script}",
        *args,
    ]
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"{script} failed with exit {result.returncode}\n{result.stderr[-4000:]}"
        )
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise SystemExit(f"{script} produced no JSON result\n{result.stdout[-2000:]}")


def summarize(payload: dict) -> dict:
    ranks = payload["ranks"]
    games = len(ranks)
    return {
        "games": games,
        "wins": sum(1 for rank in ranks if rank == 1),
        "win_rate": sum(1 for rank in ranks if rank == 1) / games,
        "top2_rate": sum(1 for rank in ranks if rank <= 2) / games,
        "avg_rank": sum(ranks) / games,
        "avg_score_diff": sum(payload["score_diffs"]) / games,
    }


def sign_test(better: int, worse: int) -> tuple[int, int, float]:
    n = better + worse
    if n == 0:
        return 0, 0, 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return n, k, min(1.0, 2 * tail / (2 ** n))


def bootstrap_ci(
    model_ranks: list[int],
    baseline_ranks: list[int],
    iterations: int = 20000,
) -> tuple[float, float]:
    rng = random.Random(12345)
    n = len(model_ranks)
    model_wins = [1 if rank == 1 else 0 for rank in model_ranks]
    baseline_wins = [1 if rank == 1 else 0 for rank in baseline_ranks]
    diffs: list[float] = []
    for _ in range(iterations):
        sample_model = 0
        sample_baseline = 0
        for _ in range(n):
            index = rng.randrange(n)
            sample_model += model_wins[index]
            sample_baseline += baseline_wins[index]
        diffs.append(sample_model / n - sample_baseline / n)
    diffs.sort()
    return diffs[int(0.025 * iterations)], diffs[int(0.975 * iterations)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Model vs heuristic strength comparison")
    parser.add_argument("--model-url", default="http://127.0.0.1:8777/predict")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument(
        "--seeds",
        default="150",
        help="comma separated seeds; results are pooled across all seeds",
    )
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise SystemExit("--seeds must list at least one seed")

    model_ranks: list[int] = []
    baseline_ranks: list[int] = []
    model_score_diffs: list[float] = []
    baseline_score_diffs: list[float] = []
    model_errors = 0

    for seed in seeds:
        shared = [
            "--games", str(args.games),
            "--target", str(args.target),
            "--max-rounds", str(args.max_rounds),
            "--seed", str(seed),
        ]

        print(f"[compare] seed={seed}: heuristic baseline...", flush=True)
        baseline_payload = run_harness("heuristicBaseline.ts", shared)
        print(f"[compare] seed={seed}: model benchmark...", flush=True)
        model_payload = run_harness(
            "benchmark.ts",
            ["--model-url", args.model_url, *shared],
        )

        model_ranks.extend(model_payload["ranks"])
        baseline_ranks.extend(baseline_payload["ranks"])
        model_score_diffs.extend(model_payload["score_diffs"])
        baseline_score_diffs.extend(baseline_payload["score_diffs"])
        model_errors += int(model_payload.get("model_errors", 0))

    games = len(model_ranks)
    model = {
        "games": games,
        "wins": sum(1 for rank in model_ranks if rank == 1),
        "win_rate": sum(1 for rank in model_ranks if rank == 1) / games,
        "top2_rate": sum(1 for rank in model_ranks if rank <= 2) / games,
        "avg_rank": sum(model_ranks) / games,
        "avg_score_diff": sum(model_score_diffs) / games,
    }
    baseline = {
        "games": games,
        "wins": sum(1 for rank in baseline_ranks if rank == 1),
        "win_rate": sum(1 for rank in baseline_ranks if rank == 1) / games,
        "top2_rate": sum(1 for rank in baseline_ranks if rank <= 2) / games,
        "avg_rank": sum(baseline_ranks) / games,
        "avg_score_diff": sum(baseline_score_diffs) / games,
    }

    print("\n=== summary (pooled) ===")
    for name, stats in (("model", model), ("baseline", baseline)):
        print(
            f"{name:9s} games={stats['games']} wins={stats['wins']} "
            f"win_rate={stats['win_rate']:.3f} top2_rate={stats['top2_rate']:.3f} "
            f"avg_rank={stats['avg_rank']:.3f} "
            f"avg_score_diff={stats['avg_score_diff']:.3f}"
        )
    print(f"model_errors={model_errors}")
    print(f"seeds={seeds} games_per_seed={args.games}")

    better = sum(1 for m, b in zip(model_ranks, baseline_ranks) if m < b)
    worse = sum(1 for m, b in zip(model_ranks, baseline_ranks) if m > b)
    tie = games - better - worse
    n, k, p_value = sign_test(better, worse)

    print("\n=== paired ranks (lower is better) ===")
    print(f"model better {better} / tie {tie} / baseline better {worse}")
    print(f"sign test: n={n} k={k} two-sided p={p_value:.4f}")

    low, high = bootstrap_ci(model_ranks, baseline_ranks)
    print(
        f"\nwin_rate delta (model - baseline) = "
        f"{model['win_rate'] - baseline['win_rate']:+.3f}"
    )
    print(f"bootstrap 95% CI: [{low:+.3f}, {high:+.3f}]")

    rank_delta = sum(b - m for m, b in zip(model_ranks, baseline_ranks)) / games
    score_delta = sum(
        m - b for m, b in zip(model_score_diffs, baseline_score_diffs)
    ) / games
    print(f"\navg rank delta (baseline - model) = {rank_delta:+.3f} (positive favours the model)")
    print(f"avg score delta (model - baseline) = {score_delta:+.3f}")


if __name__ == "__main__":
    main()
