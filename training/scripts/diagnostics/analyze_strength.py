"""Read-only analysis of the pooled strength runs in ``training/strength``.

Reports per-seat, per-seed and per-game paired statistics so we can tell
whether the model loses uniformly or only in specific seats / seeds.

Usage:
    python training/scripts/diagnostics/analyze_strength.py \
        --runs training/strength/*.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from training.a3_ai.strength_stats import (  # noqa: E402
    paired_bootstrap_ci,
    paired_rank_summary,
    sign_test,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    model_ranks: list[int] = []
    base_ranks: list[int] = []
    model_diff: list[float] = []
    base_diff: list[float] = []
    per_game: list[dict] = []

    for value in args.runs:
        path = Path(value)
        payload = json.loads(path.read_text(encoding="utf-8"))
        seeds = payload.get("seeds", [])
        per_seed = payload.get("games_per_seed", len(payload["model"]["ranks"]))
        for index, (mr, br, md, bd) in enumerate(zip(
            payload["model"]["ranks"],
            payload["baseline"]["ranks"],
            payload["model"]["score_diffs"],
            payload["baseline"]["score_diffs"],
        )):
            per_game.append({
                "file": path.name,
                "seed": seeds[index // per_seed] if seeds else None,
                "seat": index % 4,
                "model_rank": mr,
                "baseline_rank": br,
                "model_diff": md,
                "baseline_diff": bd,
                "delta": mr - br,
            })
        model_ranks.extend(int(r) for r in payload["model"]["ranks"])
        base_ranks.extend(int(r) for r in payload["baseline"]["ranks"])
        model_diff.extend(float(v) for v in payload["model"]["score_diffs"])
        base_diff.extend(float(v) for v in payload["baseline"]["score_diffs"])

    games = len(model_ranks)
    model_wins = sum(1 for r in model_ranks if r == 1)
    base_wins = sum(1 for r in base_ranks if r == 1)
    outcome = paired_rank_summary(model_ranks, base_ranks)
    n, k, p_value = sign_test(outcome["better"], outcome["worse"])
    low, high = paired_bootstrap_ci(model_ranks, base_ranks)

    report = {
        "games": games,
        "model_win_rate": model_wins / games,
        "baseline_win_rate": base_wins / games,
        "model_avg_rank": sum(model_ranks) / games,
        "baseline_avg_rank": sum(base_ranks) / games,
        "model_avg_score_diff": sum(model_diff) / games,
        "baseline_avg_score_diff": sum(base_diff) / games,
        "paired_better_tie_worse": [outcome["better"], outcome["tie"], outcome["worse"]],
        "sign_test_p": p_value,
        "win_rate_delta": (model_wins - base_wins) / games,
        "bootstrap_ci": [low, high],
    }
    print(json.dumps(report, indent=2))

    print("\n=== per seat ===")
    for seat in range(4):
        subset = [g for g in per_game if g["seat"] == seat]
        if not subset:
            continue
        mw = sum(1 for g in subset if g["model_rank"] == 1) / len(subset)
        bw = sum(1 for g in subset if g["baseline_rank"] == 1) / len(subset)
        print(
            f"seat={seat} n={len(subset):4d} model_win={mw:.3f} baseline_win={bw:.3f} "
            f"model_avg_rank={sum(g['model_rank'] for g in subset)/len(subset):.3f} "
            f"baseline_avg_rank={sum(g['baseline_rank'] for g in subset)/len(subset):.3f}"
        )

    print("\n=== per seed ===")
    seeds = sorted({g["seed"] for g in per_game if g["seed"] is not None})
    for seed in seeds:
        subset = [g for g in per_game if g["seed"] == seed]
        mw = sum(1 for g in subset if g["model_rank"] == 1) / len(subset)
        bw = sum(1 for g in subset if g["baseline_rank"] == 1) / len(subset)
        print(
            f"seed={seed} n={len(subset):4d} model_win={mw:.3f} baseline_win={bw:.3f} "
            f"rank_delta={sum(g['delta'] for g in subset)/len(subset):+.3f}"
        )

    print("\n=== model rank histogram ===")
    for rank in (1, 2, 3, 4):
        print(
            f"rank={rank} model={sum(1 for r in model_ranks if r == rank):4d} "
            f"baseline={sum(1 for r in base_ranks if r == rank):4d}"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": report, "games": per_game}, indent=2),
            encoding="utf-8",
        )
        print(f"[diag] wrote {out_path}")


if __name__ == "__main__":
    main()
