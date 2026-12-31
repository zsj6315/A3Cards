from __future__ import annotations

import random
import unittest
from dataclasses import dataclass

import numpy as np
import torch

from training.a3_ai.model import A3PolicyValueNet, ModelConfig
from training.a3_ai.pimc import PIMCConfig, PIMCPlanner
from training.a3_ai.schema import (
    GLOBAL_FEAT_DIM,
    PLAYER_FEAT_DIM,
    Action,
    ActionType,
    Observation,
    Phase,
    make_action_features,
    make_card_features,
)


@dataclass(frozen=True)
class World:
    depth: int = 0


class ToyEnv:
    def __init__(self) -> None:
        self.actions = (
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
        self.obs = Observation(
            global_feats=np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32),
            card_feats=make_card_features(own_hand=("D-4",)),
            player_feats=np.zeros((4, PLAYER_FEAT_DIM), dtype=np.float32),
            actions=self.actions,
            phase=Phase.PLAY,
        )

    def determinize(self, observation: Observation, rng: random.Random) -> World:
        return World()

    def current_seat(self, world: World) -> int:
        return 0

    def legal_actions(self, world: World) -> tuple[Action, ...]:
        return self.actions

    def apply(self, world: World, action: Action) -> World:
        return World(world.depth + 1)

    def is_terminal(self, world: World) -> bool:
        return world.depth >= 1

    def returns(self, world: World) -> tuple[float, float, float, float]:
        return (1.0, -1.0, -1.0, -1.0)

    def observation(self, world: World, seat: int) -> Observation:
        return self.obs


class PIMCSmokeTest(unittest.TestCase):
    def test_plan_returns_a_legal_action(self) -> None:
        torch.manual_seed(0)
        model = A3PolicyValueNet(ModelConfig(
            d_model=32,
            nhead=4,
            num_layers=1,
            dim_feedforward=64,
            hand_owner_head=False,
        ))
        env = ToyEnv()
        planner = PIMCPlanner(
            model,
            env,
            PIMCConfig(determinizations=2, simulations=4),
        )
        action = planner.plan(env.observation(World(), 0), random.Random(0))
        self.assertIn(action, env.actions)


if __name__ == "__main__":
    unittest.main()
