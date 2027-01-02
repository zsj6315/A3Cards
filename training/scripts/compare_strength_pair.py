"""Compare two strength runs that used the same game plan.

Both runs play against the same heuristic baseline with the same seeds, so the
per-game outcomes line up and can be compared with a paired bootstrap: the
difference of the two win rates over the same games.

The two runs must describe the *same* plan; comparing runs with different seeds,
a different game count, a different target score or a different round limit
would pair games that are not comparable and produce a meaningless interval.
The plan is therefore validated before anything is pooled.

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
    print_paired_report,
    report_paired,
)

RESULT_KIND = "a3-strength-run"


def load_runs(paths: list[str]) -> tuple[list[int], list[int], dict]:
    """Return (model ranks, baseline ranks, plan metadata) pooled over the files."""

    model_ranks: list[int] = []
    baseline_ranks: list[int] = []
    seeds: list[int] = []
    games_per_seed: set[int] = set()
    target: set[int] = set()
    max_rounds: set[int] = set()

    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("kind") != RESULT_KIND:
            raise SystemExit(
                f"{path}: not a strength result file "
                f"(kind={payload.get('kind')!r}, expected {RESULT_KIND!r})"
            )
        model_ranks.extend(int(rank) for rank in payload["model"]["ranks"])
        baseline_ranks.extend(int(rank) for rank in payload["baseline"]["ranks"])
        seeds.extend(int(seed) for seed in payload.get("seeds", []))
        games_per_seed.add(int(payload["games_per_seed"]))
        target.add(int(payload["target"]))
        max_rounds.add(int(payload["max_rounds"]))

    if len(model_ranks) != len(baseline_ranks):
        raise SystemExit("model and baseline game counts differ")
    if not model_ranks:
        raise SystemExit("the selected result files contain no games")

    plan = {
        "seeds": sorted(seeds),
        "games_per_seed": sorted(games_per_seed),
        "target": sorted(target),
        "max_rounds": sorted(max_rounds),
    }
    return model_ranks, baseline_ranks, plan


def validate_same_plan(plan_a: dict, plan_b: dict) -> None:
    """Abort when the two runs were produced with different plans."""

    mismatches = [
        f"{key}: A={plan_a[key]} B={plan_b[key]}"
        for key in ("seeds", "games_per_seed", "target", "max_rounds")
        if plan_a[key] != plan_b[key]
    ]
    if mismatches:
        raise SystemExit(
            "the two runs do not share the same plan, so their games cannot be "
            "paired:\n  " + "\n  ".join(mismatches)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", nargs="+", required=True, help="run A result files")
    parser.add_argument("--b", nargs="+", required=True, help="run B result files")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    args = parser.parse_args()

    ranks_a, _baseline_a, plan_a = load_runs(args.a)
    ranks_b, _baseline_b, plan_b = load_runs(args.b)
    validate_same_plan(plan_a, plan_b)
    if len(ranks_a) != len(ranks_b):
        raise SystemExit(
            f"game counts differ: A={len(ranks_a)} B={len(ranks_b)}; "
            "the two runs must use the same plan"
        )

    report = report_paired(ranks_a, ranks_b)

    print(f"games={report['games']}")
    print(f"plan seeds={plan_a['seeds']} games_per_seed={plan_a['games_per_seed']}")
    print(
        f"{args.label_a}: win_rate={report['win_rate_model']:.3f} "
        f"avg_rank={report['avg_rank_model']:.3f}"
    )
    print(
        f"{args.label_b}: win_rate={report['win_rate_baseline']:.3f} "
        f"avg_rank={report['avg_rank_baseline']:.3f}"
    )

    print_paired_report(report, args.label_a, args.label_b)


if __name__ == "__main__":
    main()
