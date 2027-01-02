"""Pool several strength-comparison runs into one verdict.

The runs must be produced by ``compare_strength.py --out <file>``; every
per-game rank is kept so the pooled statistics stay *paired* (same seed, same
seat, same deck for both sides).

Usage:
    python training/scripts/summarize_strength_runs.py \
        --runs training/strength/seed150.json training/strength/seed777.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.strength_stats import (
    print_paired_report,
    report_paired,
)

RESULT_KIND = "a3-strength-run"


def load_run(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != RESULT_KIND:
        raise SystemExit(
            f"{path}: not a strength result file "
            f"(kind={payload.get('kind')!r}, expected {RESULT_KIND!r})"
        )
    for side in ("model", "baseline"):
        if side not in payload:
            raise SystemExit(f"{path}: missing '{side}' results")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pool strength-comparison runs into one verdict"
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="result files written by compare_strength.py --out",
    )
    parser.add_argument(
        "--runs-dir",
        help="directory of *.json result files to pool (used with --runs)",
    )
    args = parser.parse_args()

    paths = [Path(value) for value in args.runs]
    if args.runs_dir:
        paths.extend(sorted(Path(args.runs_dir).glob("*.json")))
    paths = sorted({path.resolve() for path in paths})
    if not paths:
        raise SystemExit("no strength result files to summarise")

    model_ranks: list[int] = []
    baseline_ranks: list[int] = []
    model_score_diffs: list[float] = []
    baseline_score_diffs: list[float] = []
    model_errors = 0
    seeds: list[int] = []
    games_per_seed: set[int] = set()

    for path in paths:
        if not path.exists():
            raise SystemExit(f"{path}: result file is missing")
        payload = load_run(path)
        run_model = payload["model"]["ranks"]
        run_baseline = payload["baseline"]["ranks"]
        if len(run_model) != len(run_baseline):
            raise SystemExit(f"{path}: model and baseline game counts differ")
        model_ranks.extend(int(rank) for rank in run_model)
        baseline_ranks.extend(int(rank) for rank in run_baseline)
        model_score_diffs.extend(
            float(value) for value in payload["model"]["score_diffs"]
        )
        baseline_score_diffs.extend(
            float(value) for value in payload["baseline"]["score_diffs"]
        )
        model_errors += int(payload.get("model_errors", 0))
        seeds.extend(int(seed) for seed in payload.get("seeds", []))
        if "games_per_seed" in payload:
            games_per_seed.add(int(payload["games_per_seed"]))

    games = len(model_ranks)
    if games == 0:
        raise SystemExit("the selected result files contain no games")

    outcome = report_paired(model_ranks, baseline_ranks)

    print("=== inputs ===")
    for path in paths:
        print(f"  {path}")
    print(f"seeds={sorted(set(seeds))} games_per_seed={sorted(games_per_seed)}")

    print("\n=== summary (pooled) ===")
    print(
        f"model    games={outcome['games']} wins={outcome['wins_model']} "
        f"win_rate={outcome['win_rate_model']:.3f} "
        f"top2_rate={outcome['top2_rate_model']:.3f} "
        f"avg_rank={outcome['avg_rank_model']:.3f} "
        f"avg_score_diff={sum(model_score_diffs) / games:.3f}"
    )
    print(
        f"baseline games={outcome['games']} wins={outcome['wins_baseline']} "
        f"win_rate={outcome['win_rate_baseline']:.3f} "
        f"top2_rate={outcome['top2_rate_baseline']:.3f} "
        f"avg_rank={outcome['avg_rank_baseline']:.3f} "
        f"avg_score_diff={sum(baseline_score_diffs) / games:.3f}"
    )
    print(f"model_errors={model_errors}")

    score_delta = sum(
        m - b for m, b in zip(model_score_diffs, baseline_score_diffs)
    ) / games
    print(f"avg score delta (model - baseline) = {score_delta:+.3f}")

    print_paired_report(outcome, "model", "the heuristic baseline")


if __name__ == "__main__":
    main()
