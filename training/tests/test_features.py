from __future__ import annotations

import unittest

import numpy as np
import torch

from training.a3_ai.features import collate
from training.a3_ai.schema import (
    ACTION_FEAT_DIM,
    CARD_IDS,
    CARD_TO_INDEX,
    Action,
    ActionType,
    Observation,
    Phase,
)


def legacy_action_tensors(observations: list[Observation]) -> dict[str, torch.Tensor]:
    """Rebuild the action tensors the pre-optimisation element-wise way.

    The vectorised collate must stay bit-compatible with this construction.
    """

    batch_size = len(observations)
    max_actions = max(len(observation.actions) for observation in observations)

    action_type = torch.zeros(batch_size, max_actions, dtype=torch.long)
    action_card_mask = torch.zeros(
        batch_size, max_actions, len(CARD_IDS), dtype=torch.float32
    )
    action_feats = torch.zeros(
        batch_size, max_actions, ACTION_FEAT_DIM, dtype=torch.float32
    )
    action_mask = torch.zeros(batch_size, max_actions, dtype=torch.bool)

    for row, observation in enumerate(observations):
        for column, action in enumerate(observation.actions):
            action_type[row, column] = int(action.type)
            action_feats[row, column] = torch.from_numpy(action.feats)
            action_mask[row, column] = bool(action.legal)
            for card_id in action.card_ids:
                action_card_mask[row, column, CARD_TO_INDEX[card_id]] = 1.0

    return {
        "action_type": action_type,
        "action_card_mask": action_card_mask,
        "action_feats": action_feats,
        "action_mask": action_mask,
    }


def make_observation(count: int, seed: int) -> Observation:
    rng = np.random.default_rng(seed)
    actions = []
    for _ in range(count):
        card_count = int(rng.integers(0, 4))
        card_ids = tuple(
            str(CARD_IDS[int(rng.integers(0, len(CARD_IDS)))])
            for _ in range(card_count)
        )
        actions.append(
            Action(
                type=ActionType(int(rng.integers(0, 4))),
                card_ids=card_ids,
                feats=rng.random(ACTION_FEAT_DIM).astype(np.float32),
                legal=bool(rng.integers(0, 2)),
            )
        )
    return Observation(
        global_feats=rng.random(48).astype(np.float32),
        card_feats=rng.random((52, 32)).astype(np.float32),
        player_feats=rng.random((4, 24)).astype(np.float32),
        actions=tuple(actions),
        phase=Phase.PLAY,
    )


class CollateParityTest(unittest.TestCase):
    def test_matches_element_wise_construction(self) -> None:
        cases = [
            [make_observation(1, 1)],
            [make_observation(5, 2), make_observation(3, 3)],
            [make_observation(64, 6)],
            [make_observation(12, 7), make_observation(12, 8), make_observation(4, 9)],
        ]

        for observations in cases:
            legacy = legacy_action_tensors(observations)
            batch = collate(observations)
            for key, expected in legacy.items():
                actual = getattr(batch, key)
                self.assertTrue(
                    torch.equal(actual, expected),
                    f"{key} differs from the element-wise construction",
                )

    def test_action_tensor_dtypes(self) -> None:
        """torch.equal ignores dtypes, so the contract needs its own check."""

        batch = collate([make_observation(6, 11)])
        self.assertEqual(batch.action_type.dtype, torch.int64)
        self.assertEqual(batch.action_feats.dtype, torch.float32)
        self.assertEqual(batch.action_card_mask.dtype, torch.float32)
        self.assertEqual(batch.action_mask.dtype, torch.bool)

    def test_duplicate_card_ids_collapse_to_one(self) -> None:
        observation = Observation(
            global_feats=np.zeros(48, dtype=np.float32),
            card_feats=np.zeros((52, 32), dtype=np.float32),
            player_feats=np.zeros((4, 24), dtype=np.float32),
            actions=(
                Action(
                    type=ActionType.PLAY,
                    card_ids=(CARD_IDS[0], CARD_IDS[0], CARD_IDS[3]),
                    feats=np.zeros(ACTION_FEAT_DIM, dtype=np.float32),
                    legal=True,
                ),
            ),
            phase=Phase.PLAY,
        )
        batch = collate([observation])
        self.assertEqual(batch.action_card_mask[0, 0, CARD_TO_INDEX[CARD_IDS[0]]], 1.0)
        self.assertEqual(batch.action_card_mask[0, 0, CARD_TO_INDEX[CARD_IDS[3]]], 1.0)
        self.assertEqual(batch.action_card_mask[0, 0, CARD_TO_INDEX[CARD_IDS[1]]], 0.0)

    def test_large_action_set_stays_fast(self) -> None:
        """The tribute phase can produce six-figure action counts."""

        observation = make_observation(50000, 42)
        batch = collate([observation])
        legal = sum(1 for action in observation.actions if action.legal)
        self.assertEqual(batch.action_type.shape[1], 50000)
        self.assertEqual(batch.action_feats.shape[1], 50000)
        self.assertEqual(int(batch.action_mask.sum()), legal)


if __name__ == "__main__":
    unittest.main()
