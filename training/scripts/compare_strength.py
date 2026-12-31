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
    parser.add_argument("--seed", type=int, default=150)
    args = parser.parse_args()

    shared = [
        "--games", str(args.games),
        "--target", str(args.target),
        "--max-rounds", str(args.max_rounds),
        "--seed", str(args.seed),
    ]

    print(f"[compare] running heuristic baseline ({args.games} games)...", flush=True)
    baseline_payload = run_harness("heuristicBaseline.ts", shared)
    print(f"[compare] running model benchmark ({args.games} games)...", flush=True)
    model_payload = run_harness(
        "benchmark.ts",
        ["--model-url", args.model_url, *shared],
    )

    model = summarize(model_payload)
    baseline = summarize(baseline_payload)

    print("\n=== summary ===")
    for name, stats in (("model", model), ("baseline", baseline)):
        print(
            f"{name:9s} games={stats['games']} wins={stats['wins']} "
            f"win_rate={stats['win_rate']:.3f} top2_rate={stats['top2_rate']:.3f} "
            f"avg_rank={stats['avg_rank']:.3f} "
            f"avg_score_diff={stats['avg_score_diff']:.3f}"
        )
    if "model_errors" in model_payload:
        print(f"model_errors={model_payload['model_errors']}")

    model_ranks = model_payload["ranks"]
    baseline_ranks = baseline_payload["ranks"]
    better = sum(1 for m, b in zip(model_ranks, baseline_ranks) if m < b)
    worse = sum(1 for m, b in zip(model_ranks, baseline_ranks) if m > b)
    tie = len(model_ranks) - better - worse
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

    rank_delta = sum(b - m for m, b in zip(model_ranks, baseline_ranks)) / len(model_ranks)
    score_delta = sum(
        m - b
        for m, b in zip(model_payload["score_diffs"], baseline_payload["score_diffs"])
    ) / len(model_ranks)
    print(f"\navg rank delta (baseline - model) = {rank_delta:+.3f} (positive favours the model)")
    print(f"avg score delta (model - baseline) = {score_delta:+.3f}")

    print("\n=== per game ===")
    print("game  model_rank  baseline_rank  model_diff  baseline_diff")
    for index, (m, b, md, bd) in enumerate(
        zip(
            model_ranks,
            baseline_ranks,
            model_payload["score_diffs"],
            baseline_payload["score_diffs"],
        ),
        start=1,
    ):
        mark = " " if m == b else ("+" if m < b else "-")
        print(f"{index:4d}  {m:10d}  {b:13d}  {md:10.2f}  {bd:13.2f}  {mark}")


if __name__ == "__main__":
    main()
