"""Measure model inference latency for a single observation.

Usage:
    python training/scripts/measure_latency.py \
        --checkpoint training/runs/a3-ai-first-20261231-193111/best.pt
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch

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
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = _load_checkpoint(args.checkpoint, device)
    model.eval()

    print(f"checkpoint={args.checkpoint} step={checkpoint.get('step')} device={device}")
    print("actions  latency_ms(p50)  latency_ms(p95)")
    for action_count in (4, 16, 64, 256, 1024, 16796):
        observation = make_observation(action_count)
        durations: list[float] = []
        start = time.perf_counter()
        with torch.no_grad():
            for index in range(args.iterations + 5):
                batch = collate([observation], device=device)
                if index == 5:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    durations = []
                    start = time.perf_counter()
                output = model(
                    batch.global_feats,
                    batch.card_feats,
                    batch.player_feats,
                    batch.action_type,
                    batch.action_card_mask,
                    batch.action_feats,
                    batch.phase,
                )
                masked_softmax(output.logits, batch.action_mask)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if index >= 5:
                    durations.append((time.perf_counter() - start) * 1000 / args.iterations)
        p50 = statistics.median(durations)
        p95 = sorted(durations)[int(0.95 * len(durations)) - 1]
        print(f"{action_count:7d}  {p50:14.2f}  {p95:14.2f}")


if __name__ == "__main__":
    main()
