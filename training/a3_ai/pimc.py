"""Generic PIMC/MCTS planner used with the A3 policy/value network.

The game-specific parts are intentionally behind the GameEnv protocol:
determinization, legal actions, transitions, terminal returns and the
cheating-free observation builder. A TypeScript/Node adapter or a validated
Python simulator can implement this protocol.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import torch

from .features import collate
from .model import A3PolicyValueNet, masked_softmax
from .schema import Action, Observation


class GameEnv(Protocol):
    def determinize(self, observation: Observation, rng: random.Random) -> Any:
        ...

    def current_seat(self, world: Any) -> int:
        ...

    def legal_actions(self, world: Any) -> Sequence[Action]:
        ...

    def apply(self, world: Any, action: Action) -> Any:
        ...

    def is_terminal(self, world: Any) -> bool:
        ...

    def returns(self, world: Any) -> Sequence[float]:
        ...

    def observation(self, world: Any, seat: int) -> Observation:
        ...


ValueTransform = Callable[[Observation, int, float], float]


@dataclass(frozen=True)
class PIMCConfig:
    determinizations: int = 8
    simulations: int = 100
    c_puct: float = 1.5
    temperature: float = 1.0
    value_key: str = "value_team"
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25


@dataclass
class MCTSNode:
    prior: float = 1.0
    visits: int = 0
    value_sum: float = 0.0
    expanded: bool = False
    actions: tuple[Action, ...] = ()
    children: dict[int, "MCTSNode"] = field(default_factory=dict)

    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class PIMCPlanner:
    """A compact PIMC planner.

    For every determinization it runs a small PUCT search. The network policy
    is used as a prior and the network value bootstraps the leaf. Root visits
    are aggregated across determinizations and the most-visited action is
    returned.
    """

    def __init__(
        self,
        model: A3PolicyValueNet,
        env: GameEnv,
        config: PIMCConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        value_transform: ValueTransform | None = None,
    ) -> None:
        self.model = model
        self.env = env
        self.config = config or PIMCConfig()
        self.device = device
        self.value_transform = value_transform

    def plan(
        self,
        observation: Observation,
        rng: random.Random | None = None,
    ) -> Action:
        rng = rng or random.Random()
        votes: dict[tuple[int, tuple[str, ...]], float] = {}
        first_action: dict[tuple[int, tuple[str, ...]], Action] = {}

        for _ in range(self.config.determinizations):
            world = self.env.determinize(observation, rng)
            if self.env.is_terminal(world):
                continue
            root_seat = self.env.current_seat(world)
            root = MCTSNode()
            for _ in range(self.config.simulations):
                self._simulate(world, root, root_seat, rng, is_root=True)

            if not root.expanded:
                continue
            for index, child in root.children.items():
                action = root.actions[index]
                key = (int(action.type), tuple(sorted(action.card_ids)))
                votes[key] = votes.get(key, 0.0) + float(child.visits)
                first_action.setdefault(key, action)

        if not votes:
            return observation.actions[0]

        best_key = max(votes, key=votes.get)
        return first_action[best_key]

    def _simulate(
        self,
        world: Any,
        node: MCTSNode,
        root_seat: int,
        rng: random.Random,
        *,
        is_root: bool = False,
    ) -> float:
        if self.env.is_terminal(world):
            returns = self.env.returns(world)
            if 0 <= root_seat < len(returns):
                return float(returns[root_seat])
            return 0.0

        if not node.expanded:
            value = self._expand(world, node, root_seat)
            if is_root:
                self._add_dirichlet_noise(node, rng)
            return value

        if not node.children:
            return 0.0

        total_visits = sum(child.visits for child in node.children.values())
        best_index = max(
            node.children,
            key=lambda index: self._puct(
                node.children[index],
                total_visits,
            ),
        )
        action = node.actions[best_index]
        next_world = self.env.apply(world, action)
        value = self._simulate(
            next_world,
            node.children[best_index],
            root_seat,
            rng,
            is_root=False,
        )
        node.visits += 1
        node.value_sum += value
        return value

    def _expand(self, world: Any, node: MCTSNode, root_seat: int) -> float:
        seat = self.env.current_seat(world)
        observation = self.env.observation(world, seat)
        batch = collate([observation], device=self.device)

        with torch.no_grad():
            output = self.model(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
            )
            probs = masked_softmax(
                output.logits,
                batch.action_mask,
                self.config.temperature,
            )[0]
            if self.config.value_key == "value_score":
                raw_value = output.value_score[0]
            else:
                raw_value = output.value_team[0]

        actions = tuple(observation.actions)
        node.actions = actions
        node.children = {
            index: MCTSNode(prior=float(probs[index].item()))
            for index in range(len(actions))
        }
        node.expanded = True

        value = float(raw_value.item())
        if self.value_transform is not None:
            value = self.value_transform(observation, root_seat, value)
        return value

    def _puct(self, child: MCTSNode, total_visits: int) -> float:
        exploration = (
            self.config.c_puct
            * child.prior
            * math.sqrt(total_visits + 1.0)
            / (1.0 + child.visits)
        )
        return child.q() + exploration

    def _add_dirichlet_noise(self, node: MCTSNode, rng: random.Random) -> None:
        if self.config.dirichlet_epsilon <= 0 or not node.children:
            return
        alpha = max(self.config.dirichlet_alpha, 1e-3)
        samples = [rng.gammavariate(alpha, 1.0) for _ in node.children]
        total = sum(samples)
        if total <= 0:
            return
        epsilon = self.config.dirichlet_epsilon
        for child, sample in zip(node.children.values(), samples):
            noise = sample / total
            child.prior = (1.0 - epsilon) * child.prior + epsilon * noise
