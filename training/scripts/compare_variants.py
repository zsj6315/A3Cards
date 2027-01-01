"""Print the per-seed strength table for several result tags side by side.

Example:
    python training/scripts/compare_variants.py --tags v4net m2net m2sys
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> tuple[list[int], list[int]] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return (
        [int(rank) for rank in payload["model"]["ranks"]],
        [int(rank) for rank in payload["baseline"]["ranks"]],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--dir", default="training/strength")
    parser.add_argument("--seeds", default="11,22,33,44,55,150,777")
    args = parser.parse_args()

    seeds = [value for value in args.seeds.split(",") if value.strip()]
    for seed in seeds:
        print(f"\n=== seed {seed} ===")
        for tag in args.tags:
            loaded = load(Path(args.dir) / f"{tag}_seed{seed}.json")
            if loaded is None:
                continue
            ranks, baseline = loaded
            wins = sum(1 for rank in ranks if rank == 1)
            base_wins = sum(1 for rank in baseline if rank == 1)
            print(
                f"  {tag:12s} games={len(ranks):4d} "
                f"win={wins / len(ranks):.3f} "
                f"base_win={base_wins / len(baseline):.3f} "
                f"avg_rank={sum(ranks) / len(ranks):.3f}"
            )


if __name__ == "__main__":
    main()
