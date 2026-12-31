"""Multi-task losses for the A3 policy/value network."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .features import Batch
from .model import ModelOutput


@dataclass(frozen=True)
class LossWeights:
    policy: float = 1.0
    value: float = 1.0
    score: float = 0.2
    rank: float = 0.3
    round_reward: float = 1.0
    step_reward: float = 1.0
    belief: float = 0.1
    hand_owner: float = 0.05
    reveal: float = 0.2
    entropy: float = 0.01
    """在合法动作上均匀铺开的标签平滑系数（0 表示关闭）。"""
    label_smoothing: float = 0.0
    """按对局结果给 policy 样本加权：w = clamp(1 + k * value_target, 0.2, 2)。"""
    policy_value_weight: float = 0.0


def masked_log_softmax(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    mask = action_mask.bool()
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("each row must contain at least one legal action")
    return F.log_softmax(
        logits.masked_fill(~mask, torch.finfo(logits.dtype).min),
        dim=-1,
    )


def policy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    log_probs = masked_log_softmax(logits, action_mask)
    if label_smoothing > 0.0:
        mask = action_mask.to(target.dtype)
        uniform = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        target = (1.0 - label_smoothing) * target + label_smoothing * uniform
    per_sample = -(target * log_probs).sum(dim=-1)
    if sample_weight is not None:
        weight = sample_weight.to(per_sample.dtype)
        return (per_sample * weight).sum() / weight.sum().clamp_min(1e-6)
    return per_sample.mean()


def policy_entropy(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    log_probs = masked_log_softmax(logits, action_mask)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1).mean()


def compute_loss(
    output: ModelOutput,
    batch: Batch,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine policy, value, score, rank, belief and entropy terms."""

    weights = weights or LossWeights()

    sample_weight = None
    if weights.policy_value_weight:
        sample_weight = (
            1.0 + weights.policy_value_weight * batch.value_target
        ).clamp(0.2, 2.0)

    policy = policy_loss(
        output.logits,
        batch.policy_target,
        batch.action_mask,
        label_smoothing=weights.label_smoothing,
        sample_weight=sample_weight,
    )
    value = F.smooth_l1_loss(output.value_team, batch.value_target)
    score = F.smooth_l1_loss(output.value_score, batch.score_target)
    round_reward = F.smooth_l1_loss(output.round_reward, batch.round_reward_target)
    step_reward = F.smooth_l1_loss(output.step_reward, batch.step_reward_target)
    rank = F.cross_entropy(output.rank_logits, batch.rank_target)
    belief = F.binary_cross_entropy_with_logits(
        output.identity_logits,
        batch.identity_target,
    )
    entropy = policy_entropy(output.logits, batch.action_mask)

    hand_owner = torch.zeros((), device=output.logits.device)
    if output.hand_owner_logits is not None and batch.hand_owner_target is not None:
        hand_owner = F.binary_cross_entropy_with_logits(
            output.hand_owner_logits,
            batch.hand_owner_target,
        )

    reveal = torch.zeros((), device=output.logits.device)
    if batch.reveal_value_target is not None:
        reveal = F.smooth_l1_loss(output.reveal_q, batch.reveal_value_target)

    total = (
        weights.policy * policy
        + weights.value * value
        + weights.score * score
        + weights.round_reward * round_reward
        + weights.step_reward * step_reward
        + weights.rank * rank
        + weights.belief * belief
        + weights.hand_owner * hand_owner
        + weights.reveal * reveal
        - weights.entropy * entropy
    )

    metrics = {
        "loss": float(total.detach().item()),
        "policy": float(policy.detach().item()),
        "value": float(value.detach().item()),
        "score": float(score.detach().item()),
        "round_reward": float(round_reward.detach().item()),
        "step_reward": float(step_reward.detach().item()),
        "rank": float(rank.detach().item()),
        "belief": float(belief.detach().item()),
        "hand_owner": float(hand_owner.detach().item()),
        "reveal": float(reveal.detach().item()),
        "entropy": float(entropy.detach().item()),
    }
    return total, metrics
