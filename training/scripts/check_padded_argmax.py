"""Check whether padded action columns corrupt the argmax predictions.

The metric compares `logits.argmax(-1)` with the policy target index. When a
batch is padded to the widest row, the padded columns are illegal but still
receive logits, so an unmasked argmax can pick a padded column and report a
false miss.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.benchmark import split_samples
from training.a3_ai.config import load_config
from training.a3_ai.evaluate import _load_checkpoint
from training.a3_ai.features import collate
from training.a3_ai.selfplay_data import apply_action_cap, load_selfplay_jsonl


def masked_argmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Argmax restricted to legal actions."""

    masked = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
    return masked.argmax(dim=-1)


def evaluate(model, samples, device, batch_size: int) -> tuple[float, float]:
    hits_raw = 0
    hits_masked = 0
    total = 0
    grouped: dict[object, list] = {}
    for sample in samples:
        grouped.setdefault(sample.observation.phase, []).append(sample)

    with torch.no_grad():
        for phase_samples in grouped.values():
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
                raw_index = output.logits.argmax(dim=-1)
                masked_index = masked_argmax(output.logits, batch.action_mask)
                hits_raw += int((raw_index == target_index).sum())
                hits_masked += int((masked_index == target_index).sum())
                total += len(chunk)

    return hits_raw / total, hits_masked / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Check padded-column argmax bug")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    model, _ = _load_checkpoint(args.checkpoint, device)
    model.eval()

    raw = load_selfplay_jsonl(config.data, limit=config.training.max_samples)
    samples, _ = apply_action_cap(raw, config.training.max_actions)
    _, holdout = split_samples(
        samples,
        holdout_ratio=config.training.holdout_ratio,
        seed=config.training.seed,
        max_holdout=config.training.holdout_max_samples,
    )

    print(f"holdout={len(holdout)}")
    for label, ordered in (
        ("unsorted (mixed action counts)", list(holdout)),
        (
            "sorted by action count",
            sorted(holdout, key=lambda s: len(s.observation.actions)),
        ),
    ):
        for batch_size in (4, 8, 16):
            raw_rate, masked_rate = evaluate(model, ordered, device, batch_size)
            print(
                f"{label:32s} batch={batch_size:2d} "
                f"raw_argmax_top1={raw_rate:.4f} masked_argmax_top1={masked_rate:.4f}"
            )


if __name__ == "__main__":
    main()
