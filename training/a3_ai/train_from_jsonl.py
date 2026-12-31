"""Run a minimal training step on JSONL self-play data.

The script groups samples by decision phase, builds one small batch per phase,
sums the multi-task losses, and performs one optimizer step. This is the
integration smoke test between the TypeScript rules engine and the Python
network.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .features import collate
from .losses import LossWeights, compute_loss
from .model import A3PolicyValueNet, ModelConfig
from .selfplay_data import apply_action_cap, group_by_phase, load_selfplay_jsonl


def train_on_jsonl(
    data: str,
    *,
    batch_size: int = 8,
    steps: int = 1,
    device: str = "cpu",
    seed: int = 0,
    max_actions: int | None = None,
) -> None:
    torch.manual_seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        device = "cpu"

    samples = load_selfplay_jsonl(data)
    if not samples:
        raise SystemExit(f"no samples found in {data}")
    samples, cap_stats = apply_action_cap(samples, max_actions)
    if max_actions is not None:
        print(
            f"action cap={max_actions} "
            f"truncated_samples={cap_stats.truncated_samples} "
            f"max_actions_observed={cap_stats.max_actions_observed}"
        )
    groups = group_by_phase(samples)
    print("loaded samples:", {phase.name.lower(): len(group) for phase, group in groups.items()})

    model = A3PolicyValueNet(ModelConfig(hand_owner_head=False)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    weights = LossWeights()
    model.train()

    for step in range(1, steps + 1):
        total_loss: torch.Tensor | None = None
        phase_metrics: dict[str, dict[str, float]] = {}

        for phase, group in groups.items():
            batch_samples = group[:batch_size]
            if not batch_samples:
                continue
            batch = collate(
                [sample.observation for sample in batch_samples],
                policy_targets=[sample.policy for sample in batch_samples],
                value_targets=[sample.value for sample in batch_samples],
                score_targets=[sample.score for sample in batch_samples],
                rank_targets=[sample.rank for sample in batch_samples],
                identity_targets=np.stack(
                    [sample.identity for sample in batch_samples],
                    axis=0,
                ),
                round_reward_targets=[
                    sample.round_reward for sample in batch_samples
                ],
                step_reward_targets=[
                    sample.step_reward for sample in batch_samples
                ],
                device=device,
            )
            output = model(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
            )
            loss, metrics = compute_loss(output, batch, weights)
            phase_metrics[phase.name.lower()] = metrics
            total_loss = loss if total_loss is None else total_loss + loss

        if total_loss is None:
            raise SystemExit("no phase batches were built")

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        print(f"step {step:04d} total_loss={float(total_loss.detach().item()):.4f}")
        for phase, metrics in phase_metrics.items():
            print(
                f"  {phase}: loss={metrics['loss']:.4f} "
                f"policy={metrics['policy']:.4f} "
                f"value={metrics['value']:.4f} "
                f"rank={metrics['rank']:.4f} "
                f"belief={metrics['belief']:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one step on self-play JSONL")
    parser.add_argument("--data", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-actions",
        type=int,
        default=None,
        help="cap the legal action count per sample to bound memory use",
    )
    args = parser.parse_args()
    train_on_jsonl(
        args.data,
        batch_size=args.batch_size,
        steps=args.steps,
        device=args.device,
        seed=args.seed,
        max_actions=args.max_actions,
    )


if __name__ == "__main__":
    main()
