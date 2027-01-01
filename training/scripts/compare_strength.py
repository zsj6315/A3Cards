"""Compare a trained model against the heuristic baseline on paired games.

Both harnesses are run with the same seed, target and round count, so game i
in each run shares the same deck and the same seat under test:

    python training/scripts/compare_strength.py \
        --model-url http://127.0.0.1:8777/predict \
        --games 40 --target 5 --max-rounds 4 --seeds 150 \
        --out training/strength/seed150.json

``--out`` writes the per-game ranks so several runs can be pooled later with
``summarize_strength_runs.py``.

The model harness needs a running model server; start one with:

    python training/scripts/serve_model.py \
        --checkpoint training/runs/<run>/best.pt --port 8777
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.strength_stats import (
    paired_bootstrap_ci,
    paired_rank_summary,
    sign_test,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_KIND = "a3-strength-run"
RESULT_VERSION = 1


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


def write_result(
    path: Path,
    *,
    seeds: list[int],
    games_per_seed: int,
    target: int,
    max_rounds: int,
    model_url: str,
    model_ranks: list[int],
    baseline_ranks: list[int],
    model_score_diffs: list[float],
    baseline_score_diffs: list[float],
    model_errors: int,
) -> None:
    """Persist the per-game outcome so the pool can be rebuilt later."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": RESULT_KIND,
        "version": RESULT_VERSION,
        "seeds": seeds,
        "games_per_seed": games_per_seed,
        "target": target,
        "max_rounds": max_rounds,
        "model_url": model_url,
        "model_errors": model_errors,
        "model": {
            "ranks": model_ranks,
            "score_diffs": model_score_diffs,
        },
        "baseline": {
            "ranks": baseline_ranks,
            "score_diffs": baseline_score_diffs,
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[compare] wrote {path}")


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
    parser.add_argument(
        "--out",
        help="write the per-game result as JSON so it can be pooled later",
    )
    parser.add_argument(
        "--search-rollouts",
        type=int,
        default=0,
        help="rollouts per candidate action for inference-side search (0 disables)",
    )
    parser.add_argument("--search-topk", type=int, default=6)
    parser.add_argument("--search-prior", type=float, default=0.15)
    parser.add_argument("--search-max-actions", type=int, default=24)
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
        model_args = ["--model-url", args.model_url, *shared]
        if args.search_rollouts > 0:
            model_args.extend([
                "--search-rollouts", str(args.search_rollouts),
                "--search-topk", str(args.search_topk),
                "--search-prior", str(args.search_prior),
                "--search-max-actions", str(args.search_max_actions),
            ])
        model_payload = run_harness("benchmark.ts", model_args)

        model_ranks.extend(model_payload["ranks"])
        baseline_ranks.extend(baseline_payload["ranks"])
        model_score_diffs.extend(model_payload["score_diffs"])
        baseline_score_diffs.extend(baseline_payload["score_diffs"])
        model_errors += int(model_payload.get("model_errors", 0))

    games = len(model_ranks)
    model = summarize({"ranks": model_ranks, "score_diffs": model_score_diffs})
    baseline = summarize({"ranks": baseline_ranks, "score_diffs": baseline_score_diffs})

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

    outcome = paired_rank_summary(model_ranks, baseline_ranks)
    better = outcome["better"]
    worse = outcome["worse"]
    tie = outcome["tie"]
    n, k, p_value = sign_test(better, worse)

    print("\n=== paired ranks (lower is better) ===")
    print(f"model better {better} / tie {tie} / baseline better {worse}")
    print(f"sign test: n={n} k={k} two-sided p={p_value:.4f}")

    low, high = paired_bootstrap_ci(model_ranks, baseline_ranks)
    print(
        f"\nwin_rate delta (model - baseline) = "
        f"{model['win_rate'] - baseline['win_rate']:+.3f}"
    )
    print(f"paired bootstrap 95% CI: [{low:+.3f}, {high:+.3f}]")

    rank_delta = sum(b - m for m, b in zip(model_ranks, baseline_ranks)) / games
    score_delta = sum(
        m - b for m, b in zip(model_score_diffs, baseline_score_diffs)
    ) / games
    print(f"\navg rank delta (baseline - model) = {rank_delta:+.3f} (positive favours the model)")
    print(f"avg score delta (model - baseline) = {score_delta:+.3f}")

    if args.out:
        write_result(
            Path(args.out),
            seeds=seeds,
            games_per_seed=args.games,
            target=args.target,
            max_rounds=args.max_rounds,
            model_url=args.model_url,
            model_ranks=model_ranks,
            baseline_ranks=baseline_ranks,
            model_score_diffs=model_score_diffs,
            baseline_score_diffs=baseline_score_diffs,
            model_errors=model_errors,
        )


if __name__ == "__main__":
    main()
