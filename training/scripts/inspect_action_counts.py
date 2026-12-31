"""Check how often inference sees more legal actions than training did.

Training used `max_actions=256`; the model server scores the full legal
action set. This script reports the action-count distribution of the
self-play data per phase and how much of it exceeds the training cap.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.selfplay_data import apply_action_cap, load_selfplay_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect action count distribution")
    parser.add_argument("--data", default="training/data/selfplay.jsonl")
    parser.add_argument("--max-actions", type=int, default=256)
    args = parser.parse_args()

    samples = load_selfplay_jsonl(args.data)
    per_phase = collections.defaultdict(list)
    for sample in samples:
        per_phase[sample.observation.phase.name.lower()].append(
            len(sample.observation.actions)
        )

    print(f"samples={len(samples)} training_cap={args.max_actions}")
    print("phase    count    median      p95      max   over_cap")
    for phase, counts in sorted(per_phase.items()):
        counts.sort()
        median = counts[len(counts) // 2]
        p95 = counts[int(0.95 * len(counts)) - 1]
        over = sum(1 for count in counts if count > args.max_actions)
        print(
            f"{phase:7s} {len(counts):6d} {median:9d} {p95:7d} {counts[-1]:8d} "
            f"{over:9d} ({over / len(counts) * 100:.1f}%)"
        )

    capped, stats = apply_action_cap(samples, args.max_actions)
    print(
        f"\nafter cap: truncated_samples={stats.truncated_samples} "
        f"({stats.truncated_samples / len(samples) * 100:.2f}% of all samples)"
    )


if __name__ == "__main__":
    main()
