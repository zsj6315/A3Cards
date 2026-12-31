"""Measure the train/inference action-set mismatch.

Training capped the legal action list at `training.max_actions` (256), but
inference scores the full legal action set. This script compares the model's
agreement with the heuristic target on the capped set (training view) and on
the full set (inference view) to show how much the mismatch costs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.benchmark import split_samples
from training.a3_ai.config import load_config
from training.a3_ai.evaluate import _load_checkpoint
from training.a3_ai.features import collate
from training.a3_ai.model import masked_softmax
from training.a3_ai.selfplay_data import apply_action_cap, load_selfplay_jsonl


def top1(model, samples, device, batch_size: int) -> dict[str, float]:
    per_phase_hits: dict[str, list[int]] = {}
    per_phase_total: dict[str, list[int]] = {}
    grouped: dict[object, list] = {}
    for sample in samples:
        grouped.setdefault(sample.observation.phase, []).append(sample)

    with torch.no_grad():
        for phase, phase_samples in grouped.items():
            for start in range(0, len(phase_samples), batch_size):
                chunk = phase_samples[start:start + batch_size]
                batch = collate(
                    [sample.observation for sample in chunk],
                    policy_targets=[sample.policy for sample in chunk],
                    device=device,
                )
                output = model.forward_chunked(
                    batch.global_feats,
                    batch.card_feats,
                    batch.player_feats,
                    batch.action_type,
                    batch.action_card_mask,
                    batch.action_feats,
                    batch.phase,
                )
                target_index = batch.policy_target.argmax(dim=-1)
                pred_index = output.logits.argmax(dim=-1)
                hits = (pred_index == target_index)
                for row in range(len(chunk)):
                    phase_name = chunk[row].observation.phase.name.lower()
                    per_phase_hits.setdefault(phase_name, []).append(int(hits[row]))
                    per_phase_total.setdefault(phase_name, []).append(1)

    results: dict[str, float] = {}
    for phase, values in per_phase_hits.items():
        results[phase] = sum(values) / len(values)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure action-set mismatch")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=600)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    model, _ = _load_checkpoint(args.checkpoint, device)
    model.eval()

    raw = load_selfplay_jsonl(config.data, limit=config.training.max_samples)
    _, holdout = split_samples(
        raw,
        holdout_ratio=config.training.holdout_ratio,
        seed=config.training.seed,
        max_holdout=config.training.holdout_max_samples,
    )
    holdout = holdout[:args.limit]

    capped, stats = apply_action_cap(holdout, config.training.max_actions)
    print(f"holdout samples={len(holdout)} cap={config.training.max_actions}")
    print(f"truncated_samples={stats.truncated_samples}")

    print("\n--- training view (capped action list) ---")
    for phase, value in sorted(top1(model, capped, device, 8).items()):
        print(f"  {phase:8s} top1={value:.4f}")

    print("\n--- inference view (full action list) ---")
    for phase, value in sorted(top1(model, holdout, device, 8).items()):
        print(f"  {phase:8s} top1={value:.4f}")


if __name__ == "__main__":
    main()
