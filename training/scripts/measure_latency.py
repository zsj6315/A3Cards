"""Measure model inference latency for a single observation.

Usage:
    python training/scripts/measure_latency.py \
        --checkpoint training/runs/a3-ai-first-20261231-193111/best.pt
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.evaluate import _load_checkpoint
from training.a3_ai.features import collate
from training.a3_ai.model import masked_softmax
from training.a3_ai.schema import Action, ActionType, Observation, Phase


def make_observation(action_count: int) -> Observation:
    actions = tuple(
        Action(
            type=ActionType.PLAY,
            card_ids=(),
            feats=np.zeros(25, dtype=np.float32),
            legal=True,
        )
        for _ in range(action_count)
    )
    return Observation(
        global_feats=np.zeros(48, dtype=np.float32),
        card_feats=np.zeros((52, 32), dtype=np.float32),
        player_feats=np.zeros((4, 24), dtype=np.float32),
        actions=actions,
        phase=Phase.PLAY,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure inference latency")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--action-chunk-size", type=int, default=4096)
    parser.add_argument(
        "--action-counts",
        default="4,16,64,256,1024,16796",
        help="comma separated legal-action counts to measure",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = _load_checkpoint(args.checkpoint, device)
    model.eval()

    action_counts = [
        int(value) for value in args.action_counts.split(",") if value.strip()
    ]

    print(f"checkpoint={args.checkpoint} step={checkpoint.get('step')} device={device}")
    print(f"action_chunk_size={args.action_chunk_size}")
    print("actions  latency_ms(p50)  latency_ms(p95)  peak_gpu_mb")
    print("  (per-decision cost: featurise + chunked forward + softmax)")

    for action_count in action_counts:
        observation = make_observation(action_count)
        durations: list[float] = []
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for index in range(args.iterations + 5):
                # The timer has to be restarted for every iteration: keeping a
                # single start marker makes the collected values cumulative
                # running averages, so the reported median is roughly half the
                # real per-decision latency.
                start = time.perf_counter()
                batch = collate([observation], device=device)
                output = model.forward_chunked(
                    batch.global_feats,
                    batch.card_feats,
                    batch.player_feats,
                    batch.action_type,
                    batch.action_card_mask,
                    batch.action_feats,
                    batch.phase,
                    action_chunk_size=args.action_chunk_size,
                )
                masked_softmax(output.logits, batch.action_mask)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if index >= 5:
                    durations.append((time.perf_counter() - start) * 1000)
        p50 = statistics.median(durations)
        p95 = sorted(durations)[int(0.95 * len(durations)) - 1]
        peak_mb = (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        )
        print(f"{action_count:7d}  {p50:14.2f}  {p95:14.2f}  {peak_mb:12.1f}")


if __name__ == "__main__":
    main()
