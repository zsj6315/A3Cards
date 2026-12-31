"""Offline benchmark on held-out self-play decision points."""

from __future__ import annotations

import math
import random
from typing import Iterable

import numpy as np
import torch

from .features import collate
from .losses import masked_log_softmax
from .model import A3PolicyValueNet, masked_argmax
from .selfplay_data import SelfPlaySample, group_by_phase


def split_samples(
    samples: list[SelfPlaySample],
    *,
    holdout_ratio: float = 0.2,
    seed: int = 0,
    max_holdout: int | None = None,
) -> tuple[list[SelfPlaySample], list[SelfPlaySample]]:
    if len(samples) < 2:
        return list(samples), []
    indices = list(range(len(samples)))
    random.Random(seed).shuffle(indices)
    holdout_count = max(1, int(round(len(samples) * holdout_ratio)))
    if max_holdout is not None:
        holdout_count = min(holdout_count, max_holdout)
    holdout_count = min(holdout_count, len(samples) - 1)
    holdout_indices = set(indices[:holdout_count])
    train = [sample for index, sample in enumerate(samples) if index not in holdout_indices]
    holdout = [sample for index, sample in enumerate(samples) if index in holdout_indices]
    return train, holdout


def _metric_sums() -> dict[str, float]:
    return {
        "samples": 0.0,
        "policy_top1": 0.0,
        "policy_nll": 0.0,
        "policy_entropy": 0.0,
        "value_mae": 0.0,
        "value_rmse": 0.0,
        "score_mae": 0.0,
        "round_reward_mae": 0.0,
        "step_reward_mae": 0.0,
        "rank_acc": 0.0,
        "identity_correct": 0.0,
        "identity_total": 0.0,
    }


def _finalize_sums(sums: dict[str, float]) -> dict[str, float | None]:
    count = max(1.0, sums["samples"])
    identity_total = sums["identity_total"]
    return {
        "samples": int(sums["samples"]),
        "policy_top1": sums["policy_top1"] / count,
        "policy_nll": sums["policy_nll"] / count,
        "policy_entropy": sums["policy_entropy"] / count,
        "value_mae": sums["value_mae"] / count,
        "value_rmse": math.sqrt(sums["value_rmse"] / count),
        "score_mae": sums["score_mae"] / count,
        "round_reward_mae": sums["round_reward_mae"] / count,
        "step_reward_mae": sums["step_reward_mae"] / count,
        "rank_acc": sums["rank_acc"] / count,
        "identity_acc": (
            sums["identity_correct"] / identity_total
            if identity_total > 0
            else None
        ),
    }


def evaluate_offline(
    model: A3PolicyValueNet,
    samples: Iterable[SelfPlaySample],
    *,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    sample_list = list(samples)
    groups = group_by_phase(sample_list)
    if not groups:
        return {"samples": 0, "overall": _finalize_sums(_metric_sums()), "by_phase": {}}

    was_training = model.training
    model.eval()
    overall_sums = _metric_sums()
    by_phase: dict[str, dict[str, float | None]] = {}

    try:
        with torch.no_grad():
            for phase, group in groups.items():
                sums = _metric_sums()
                for start in range(0, len(group), batch_size):
                    chunk = group[start:start + batch_size]
                    batch = collate(
                        [sample.observation for sample in chunk],
                        policy_targets=[sample.policy for sample in chunk],
                        value_targets=[sample.value for sample in chunk],
                        score_targets=[sample.score for sample in chunk],
                        rank_targets=[sample.rank for sample in chunk],
                        identity_targets=np.stack(
                            [sample.identity for sample in chunk],
                            axis=0,
                        ),
                        round_reward_targets=[
                            sample.round_reward for sample in chunk
                        ],
                        step_reward_targets=[
                            sample.step_reward for sample in chunk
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
                    log_probs = masked_log_softmax(output.logits, batch.action_mask)
                    probs = log_probs.exp()
                    target_index = batch.policy_target.argmax(dim=-1)
                    # Padded columns are illegal but still carry logits, so the
                    # argmax must be restricted to the legal actions.
                    pred_index = masked_argmax(output.logits, batch.action_mask)
                    actual = float(batch.global_feats.size(0))

                    sums["samples"] += actual
                    sums["policy_top1"] += float((pred_index == target_index).sum().item())
                    sums["policy_nll"] += float(
                        -(batch.policy_target * log_probs).sum(dim=-1).sum().item()
                    )
                    sums["policy_entropy"] += float(
                        -(probs * log_probs).sum(dim=-1).sum().item()
                    )
                    value_error = (output.value_team - batch.value_target).abs()
                    sums["value_mae"] += float(value_error.sum().item())
                    sums["value_rmse"] += float((value_error ** 2).sum().item())
                    sums["score_mae"] += float(
                        (output.value_score - batch.score_target).abs().sum().item()
                    )
                    sums["round_reward_mae"] += float(
                        (output.round_reward - batch.round_reward_target).abs().sum().item()
                    )
                    sums["step_reward_mae"] += float(
                        (output.step_reward - batch.step_reward_target).abs().sum().item()
                    )
                    sums["rank_acc"] += float(
                        (output.rank_logits.argmax(dim=-1) == batch.rank_target)
                        .sum()
                        .item()
                    )

                    identity_mask = batch.identity_target.sum(dim=-1) > 0
                    identity_pred = output.identity_logits.argmax(dim=-1)
                    identity_gold = batch.identity_target.argmax(dim=-1)
                    correct = (identity_pred == identity_gold) & identity_mask
                    sums["identity_correct"] += float(correct.sum().item())
                    sums["identity_total"] += float(identity_mask.sum().item())

                finalized = _finalize_sums(sums)
                by_phase[phase.name.lower()] = finalized
                for key in overall_sums:
                    overall_sums[key] += sums[key]

        overall = _finalize_sums(overall_sums)
        return {
            "samples": int(overall_sums["samples"]),
            "overall": overall,
            "by_phase": by_phase,
        }
    finally:
        model.train(was_training)


def verify_score(metrics: dict[str, object], metric: str) -> float:
    overall = metrics.get("overall")
    if not isinstance(overall, dict) or metric not in overall:
        raise KeyError(f"verification metric {metric!r} not found in benchmark metrics")
    value = overall[metric]
    if value is None:
        raise ValueError(f"verification metric {metric!r} is None")
    return float(value)
