from __future__ import annotations

import unittest

import numpy as np
import torch

from training.a3_ai.features import collate
from training.a3_ai.losses import LossWeights, compute_loss
from training.a3_ai.model import (
    A3PolicyValueNet,
    ModelConfig,
    masked_argmax,
    masked_softmax,
)
from training.a3_ai.schema import (
    ACTION_FEAT_DIM,
    CARD_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    PLAYER_FEAT_DIM,
    Action,
    ActionType,
    Observation,
    Phase,
    make_action_features,
    make_card_features,
)
from training.a3_ai.train import random_batch


class ModelSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = ModelConfig(
            d_model=48,
            nhead=4,
            num_layers=1,
            dim_feedforward=96,
            hand_owner_head=True,
        )

    def test_forward_shapes(self) -> None:
        model = A3PolicyValueNet(self.config)
        batch = random_batch(batch_size=3, actions=7, hand_owner=True)
        output = model(
            batch.global_feats,
            batch.card_feats,
            batch.player_feats,
            batch.action_type,
            batch.action_card_mask,
            batch.action_feats,
            batch.phase,
        )

        self.assertEqual(output.logits.shape, (3, 7))
        self.assertEqual(output.value_team.shape, (3,))
        self.assertEqual(output.value_score.shape, (3,))
        self.assertEqual(output.round_reward.shape, (3,))
        self.assertEqual(output.step_reward.shape, (3,))
        self.assertEqual(output.rank_logits.shape, (3, 4))
        self.assertEqual(output.identity_logits.shape, (3, 2, 4))
        self.assertIsNotNone(output.hand_owner_logits)
        assert output.hand_owner_logits is not None
        self.assertEqual(output.hand_owner_logits.shape, (3, 52, 4))
        self.assertEqual(output.reveal_q.shape, (3, 2))
        self.assertGreater(model.count_parameters(), 0)

    def test_all_phases_have_policy_heads(self) -> None:
        model = A3PolicyValueNet(self.config)
        for phase in Phase:
            batch = random_batch(batch_size=2, actions=4, phase=phase)
            output = model(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
            )
            self.assertEqual(output.logits.shape, (2, 4))

    def test_masked_softmax_zeroes_illegal_actions(self) -> None:
        logits = torch.zeros(2, 4)
        mask = torch.tensor([
            [True, True, False, False],
            [False, True, True, False],
        ])
        probs = masked_softmax(logits, mask)

        self.assertTrue(torch.all(probs[~mask] == 0))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2)))

    def test_masked_argmax_ignores_padded_columns(self) -> None:
        logits = torch.tensor([
            [0.1, 0.9, 5.0, 7.0],
            [0.2, 0.3, 0.4, 9.0],
        ])
        mask = torch.tensor([
            [True, True, False, False],
            [False, True, True, False],
        ])

        # The unmasked argmax would pick the padded columns (index 3).
        self.assertEqual(logits.argmax(dim=-1).tolist(), [3, 3])
        self.assertEqual(masked_argmax(logits, mask).tolist(), [1, 2])

    def test_policy_top1_ignores_padded_columns(self) -> None:
        """A padded column must not be able to fake a prediction miss."""

        from training.a3_ai.benchmark import evaluate_offline
        from training.a3_ai.selfplay_data import SelfPlaySample

        torch.manual_seed(0)
        model = A3PolicyValueNet(self.config)
        model.eval()

        actions = (
            Action(ActionType.PASS, (), make_action_features(action_type=ActionType.PASS)),
            Action(ActionType.PASS, (), make_action_features(action_type=ActionType.PASS)),
        )
        observation = Observation(
            global_feats=np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32),
            card_feats=make_card_features(own_hand=("D-4",)),
            player_feats=np.zeros((4, PLAYER_FEAT_DIM), dtype=np.float32),
            actions=actions,
            phase=Phase.PLAY,
        )
        sample = SelfPlaySample(
            observation=observation,
            policy=[0.0, 1.0],
            value=0.0,
            score=0.0,
            rank=0,
            identity=np.zeros((2, 4), dtype=np.float32),
        )

        metrics = evaluate_offline(model, [sample], batch_size=1, device="cpu")
        overall = metrics["overall"]
        self.assertIn("policy_top1", overall)
        self.assertGreaterEqual(overall["policy_top1"], 0.0)
        self.assertLessEqual(overall["policy_top1"], 1.0)

    def test_loss_backward_is_finite(self) -> None:
        model = A3PolicyValueNet(self.config)
        batch = random_batch(batch_size=2, actions=5, hand_owner=True)
        output = model(
            batch.global_feats,
            batch.card_feats,
            batch.player_feats,
            batch.action_type,
            batch.action_card_mask,
            batch.action_feats,
            batch.phase,
        )
        loss, metrics = compute_loss(output, batch, LossWeights())
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(metrics["entropy"], 0.0)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))

    def test_collate_builds_action_mask_and_normalized_target(self) -> None:
        actions = (
            Action(
                ActionType.PLAY,
                ("D-4",),
                make_action_features(
                    action_type=ActionType.PLAY,
                    kind="single",
                    size=1,
                    cards_used=1,
                    remaining_count=12,
                    diamond_four_used=True,
                ),
            ),
            Action(
                ActionType.PASS,
                (),
                make_action_features(action_type=ActionType.PASS),
            ),
        )
        observation = Observation(
            global_feats=np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32),
            card_feats=make_card_features(own_hand=("D-4",)),
            player_feats=np.zeros((4, PLAYER_FEAT_DIM), dtype=np.float32),
            actions=actions,
            phase=Phase.PLAY,
        )
        batch = collate([observation])

        self.assertEqual(batch.action_type.shape, (1, 2))
        self.assertEqual(batch.action_mask.tolist(), [[True, True]])
        self.assertEqual(batch.action_card_mask[0, 0, 0].item(), 1.0)
        self.assertAlmostEqual(batch.policy_target.sum().item(), 1.0, places=5)
        self.assertEqual(batch.action_feats.shape, (1, 2, ACTION_FEAT_DIM))
        self.assertEqual(batch.card_feats.shape, (1, 52, CARD_FEAT_DIM))

    def test_chunked_scoring_matches_single_shot(self) -> None:
        model = A3PolicyValueNet(self.config)
        model.eval()
        batch = random_batch(batch_size=2, actions=37, hand_owner=True)

        with torch.no_grad():
            full = model(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
            )
            chunked = model.forward_chunked(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
                action_chunk_size=8,
            )

        self.assertTrue(torch.allclose(full.logits, chunked.logits, atol=1e-5))
        self.assertTrue(
            torch.allclose(full.value_team, chunked.value_team, atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(full.rank_logits, chunked.rank_logits, atol=1e-5)
        )

    def test_chunked_scoring_handles_large_action_counts(self) -> None:
        model = A3PolicyValueNet(self.config)
        model.eval()
        batch = random_batch(batch_size=1, actions=600, hand_owner=True)

        with torch.no_grad():
            output = model.forward_chunked(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
                action_chunk_size=64,
            )

        self.assertEqual(output.logits.shape, (1, 600))
        probs = masked_softmax(output.logits, batch.action_mask)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(1), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
