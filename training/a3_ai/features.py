"""Tensor collation for A3 observations and legal actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .schema import (
    ACTION_FEAT_DIM,
    CARD_FEAT_DIM,
    CARD_IDS,
    CARD_TO_INDEX,
    GLOBAL_FEAT_DIM,
    PLAYER_FEAT_DIM,
    Action,
    Observation,
    Phase,
)


@dataclass
class Batch:
    """A padded batch for one decision phase.

    All observations in a batch must share the same phase. Training can group
    play/return/pick/reveal samples into separate batches.
    """

    global_feats: torch.Tensor          # [B, G]
    card_feats: torch.Tensor            # [B, 52, C]
    player_feats: torch.Tensor          # [B, 4, P]
    action_type: torch.Tensor           # [B, A]
    action_card_mask: torch.Tensor      # [B, A, 52]
    action_feats: torch.Tensor          # [B, A, F]
    action_mask: torch.Tensor           # [B, A] bool
    phase: Phase
    policy_target: torch.Tensor         # [B, A], sums to 1 over legal actions
    value_target: torch.Tensor          # [B]
    score_target: torch.Tensor          # [B]
    rank_target: torch.Tensor           # [B] long
    identity_target: torch.Tensor       # [B, 2, 4]
    round_reward_target: torch.Tensor   # [B]
    step_reward_target: torch.Tensor    # [B]
    hand_owner_target: torch.Tensor | None  # [B, 52, 4] or None
    reveal_value_target: torch.Tensor | None  # [B, 2] or None

    def to(self, device: str | torch.device) -> "Batch":
        return Batch(
            global_feats=self.global_feats.to(device),
            card_feats=self.card_feats.to(device),
            player_feats=self.player_feats.to(device),
            action_type=self.action_type.to(device),
            action_card_mask=self.action_card_mask.to(device),
            action_feats=self.action_feats.to(device),
            action_mask=self.action_mask.to(device),
            phase=self.phase,
            policy_target=self.policy_target.to(device),
            value_target=self.value_target.to(device),
            score_target=self.score_target.to(device),
            rank_target=self.rank_target.to(device),
            identity_target=self.identity_target.to(device),
            round_reward_target=self.round_reward_target.to(device),
            step_reward_target=self.step_reward_target.to(device),
            hand_owner_target=None
            if self.hand_owner_target is None
            else self.hand_owner_target.to(device),
            reveal_value_target=None
            if self.reveal_value_target is None
            else self.reveal_value_target.to(device),
        )


def _normalize_policy_target(
    target: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    target = target * action_mask.float()
    total = target.sum(dim=-1, keepdim=True)
    uniform = action_mask.float()
    uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return torch.where(total > 0, target / total.clamp(min=1e-8), uniform)


def collate(
    observations: Sequence[Observation],
    *,
    policy_targets: Sequence[Sequence[float]] | None = None,
    value_targets: Sequence[float] | None = None,
    score_targets: Sequence[float] | None = None,
    rank_targets: Sequence[int] | None = None,
    identity_targets: np.ndarray | torch.Tensor | None = None,
    round_reward_targets: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    step_reward_targets: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    hand_owner_targets: np.ndarray | torch.Tensor | None = None,
    reveal_value_targets: np.ndarray | torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> Batch:
    """Pad observations and legal actions into a batched tensor bundle.

    policy_targets may be search visit counts or a one-hot policy. They are
    masked to legal actions and renormalized per row.
    """

    if not observations:
        raise ValueError("observations must not be empty")

    phase = observations[0].phase
    if any(observation.phase is not phase for observation in observations):
        raise ValueError("all observations in a batch must share the same phase")

    batch_size = len(observations)
    max_actions = max(len(observation.actions) for observation in observations)
    if max_actions == 0:
        raise ValueError("every observation must contain at least one action")

    global_feats = torch.zeros(batch_size, GLOBAL_FEAT_DIM, dtype=torch.float32)
    card_feats = torch.zeros(
        batch_size, len(CARD_IDS), CARD_FEAT_DIM, dtype=torch.float32
    )
    player_feats = torch.zeros(
        batch_size, 4, PLAYER_FEAT_DIM, dtype=torch.float32
    )
    action_card_mask = torch.zeros(
        batch_size, max_actions, len(CARD_IDS), dtype=torch.float32
    )
    # The tribute phase can produce six-figure legal-action counts, so the
    # per-action work below is fully vectorised: assigning one torch scalar at
    # a time cost ~13s for a 167,960-action observation. The action tensors are
    # built in numpy first so each row is written once instead of being copied
    # into a pre-allocated torch buffer.
    action_type_np = np.zeros((batch_size, max_actions), dtype=np.int64)
    action_feats_np = np.zeros(
        (batch_size, max_actions, ACTION_FEAT_DIM), dtype=np.float32
    )
    action_mask_np = np.zeros((batch_size, max_actions), dtype=bool)
    card_rows: list[np.ndarray] = []
    card_columns: list[np.ndarray] = []
    card_indices: list[np.ndarray] = []

    for row, observation in enumerate(observations):
        actions = observation.actions
        count = len(actions)

        global_feats[row] = torch.from_numpy(observation.global_feats)
        card_feats[row] = torch.from_numpy(observation.card_feats)
        player_feats[row] = torch.from_numpy(observation.player_feats)

        action_type_np[row, :count] = [int(action.type) for action in actions]
        action_feats_np[row, :count] = np.array(
            [np.asarray(action.feats, dtype=np.float32) for action in actions],
            dtype=np.float32,
        )
        action_mask_np[row, :count] = [bool(action.legal) for action in actions]

        # Card references are collected into typed arrays: growing Python
        # lists of ints cost ~9MB of transient objects at A=167,960.
        counts = np.fromiter(
            (len(action.card_ids) for action in actions),
            dtype=np.int64,
            count=count,
        )
        total = int(counts.sum())
        if total == 0:
            continue
        card_indices.append(
            np.fromiter(
                (
                    CARD_TO_INDEX[card_id]
                    for action in actions
                    for card_id in action.card_ids
                ),
                dtype=np.int64,
                count=total,
            )
        )
        card_columns.append(np.repeat(np.arange(count, dtype=np.int64), counts))
        card_rows.append(np.full(total, row, dtype=np.int64))

    action_type = torch.from_numpy(action_type_np)
    action_feats = torch.from_numpy(action_feats_np)
    action_mask = torch.from_numpy(action_mask_np)

    if card_rows:
        action_card_mask[
            torch.from_numpy(np.concatenate(card_rows)),
            torch.from_numpy(np.concatenate(card_columns)),
            torch.from_numpy(np.concatenate(card_indices)),
        ] = 1.0

    if not bool(action_mask.any(dim=1).all()):
        raise ValueError("each observation must contain at least one legal action")

    if policy_targets is None:
        policy_target = torch.zeros(batch_size, max_actions, dtype=torch.float32)
        policy_target = _normalize_policy_target(policy_target, action_mask)
    else:
        if len(policy_targets) != batch_size:
            raise ValueError("policy_targets length must match observations")
        policy_target = torch.zeros(batch_size, max_actions, dtype=torch.float32)
        for row, target in enumerate(policy_targets):
            target_tensor = torch.as_tensor(target, dtype=torch.float32)
            if target_tensor.numel() != len(observations[row].actions):
                raise ValueError(
                    "each policy target must match its observation action count"
                )
            policy_target[row, : target_tensor.numel()] = target_tensor
        policy_target = _normalize_policy_target(policy_target, action_mask)

    value_target = torch.zeros(batch_size, dtype=torch.float32)
    if value_targets is not None:
        if len(value_targets) != batch_size:
            raise ValueError("value_targets length must match observations")
        value_target = torch.as_tensor(value_targets, dtype=torch.float32)

    score_target = torch.zeros(batch_size, dtype=torch.float32)
    if score_targets is not None:
        if len(score_targets) != batch_size:
            raise ValueError("score_targets length must match observations")
        score_target = torch.as_tensor(score_targets, dtype=torch.float32)

    rank_target = torch.zeros(batch_size, dtype=torch.long)
    if rank_targets is not None:
        if len(rank_targets) != batch_size:
            raise ValueError("rank_targets length must match observations")
        rank_target = torch.as_tensor(rank_targets, dtype=torch.long)

    if identity_targets is None:
        identity_target = torch.zeros(batch_size, 2, 4, dtype=torch.float32)
    else:
        identity_target = torch.as_tensor(identity_targets, dtype=torch.float32)
        if identity_target.shape != (batch_size, 2, 4):
            raise ValueError("identity_targets must have shape [B, 2, 4]")

    round_reward_target = torch.zeros(batch_size, dtype=torch.float32)
    if round_reward_targets is not None:
        if len(round_reward_targets) != batch_size:
            raise ValueError("round_reward_targets length must match observations")
        round_reward_target = torch.as_tensor(
            round_reward_targets,
            dtype=torch.float32,
        )

    step_reward_target = torch.zeros(batch_size, dtype=torch.float32)
    if step_reward_targets is not None:
        if len(step_reward_targets) != batch_size:
            raise ValueError("step_reward_targets length must match observations")
        step_reward_target = torch.as_tensor(
            step_reward_targets,
            dtype=torch.float32,
        )

    hand_owner_target: torch.Tensor | None = None
    if hand_owner_targets is not None:
        hand_owner_target = torch.as_tensor(hand_owner_targets, dtype=torch.float32)
        if hand_owner_target.shape != (batch_size, len(CARD_IDS), 4):
            raise ValueError("hand_owner_targets must have shape [B, 52, 4]")

    reveal_value_target: torch.Tensor | None = None
    if reveal_value_targets is not None:
        reveal_value_target = torch.as_tensor(
            reveal_value_targets,
            dtype=torch.float32,
        )
        if reveal_value_target.shape != (batch_size, 2):
            raise ValueError("reveal_value_targets must have shape [B, 2]")

    return Batch(
        global_feats=global_feats,
        card_feats=card_feats,
        player_feats=player_feats,
        action_type=action_type,
        action_card_mask=action_card_mask,
        action_feats=action_feats,
        action_mask=action_mask,
        phase=phase,
        policy_target=policy_target,
        value_target=value_target,
        score_target=score_target,
        rank_target=rank_target,
        identity_target=identity_target,
        round_reward_target=round_reward_target,
        step_reward_target=step_reward_target,
        hand_owner_target=hand_owner_target,
        reveal_value_target=reveal_value_target,
    ).to(device)


def single_action_batch(
    observation: Observation,
    *,
    device: str | torch.device = "cpu",
) -> Batch:
    """Inference helper for one observation."""

    return collate([observation], device=device)
