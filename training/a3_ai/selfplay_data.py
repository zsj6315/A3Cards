"""Load JSONL observations produced by training/bridge/selfplay.ts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import (
    Action,
    ActionType,
    Observation,
    Phase,
)


_PHASE_BY_NAME: dict[str, Phase] = {
    "play": Phase.PLAY,
    "return": Phase.RETURN,
    "pick": Phase.PICK,
    "reveal": Phase.REVEAL,
}


@dataclass
class SelfPlaySample:
    observation: Observation
    policy: list[float]
    value: float
    score: float
    rank: int
    identity: np.ndarray
    round_reward: float = 0.0
    step_reward: float = 0.0


def parse_sample(payload: dict) -> SelfPlaySample:
    phase = _PHASE_BY_NAME[payload["phase"]]
    actions = tuple(
        Action(
            type=ActionType(int(action["type"])),
            card_ids=tuple(action["cards"]),
            feats=np.asarray(action["feats"], dtype=np.float32),
            legal=bool(action.get("legal", True)),
        )
        for action in payload["actions"]
    )
    observation = Observation(
        global_feats=np.asarray(payload["global"], dtype=np.float32),
        card_feats=np.asarray(payload["cards"], dtype=np.float32),
        player_feats=np.asarray(payload["players"], dtype=np.float32),
        actions=actions,
        phase=phase,
    )

    policy = [float(value) for value in payload["policy"]]
    if len(policy) != len(actions):
        raise ValueError("policy length must match action count")

    identity = np.asarray(payload.get("identity", np.zeros((2, 4))), dtype=np.float32)
    if identity.shape != (2, 4):
        raise ValueError("identity target must have shape [2, 4]")

    return SelfPlaySample(
        observation=observation,
        policy=policy,
        value=float(payload.get("value", 0.0)),
        score=float(payload.get("score", 0.0)),
        rank=max(0, min(3, int(payload.get("rank", 0)))),
        identity=identity,
        round_reward=max(0.0, min(1.0, float(payload.get("round_reward", 0.0)))),
        step_reward=max(-1.0, min(1.0, float(payload.get("step_reward", 0.0)))),
    )


def load_selfplay_jsonl(
    path: str | Path,
    *,
    phase: Phase | None = None,
    limit: int | None = None,
) -> list[SelfPlaySample]:
    samples: list[SelfPlaySample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                sample = parse_sample(payload)
            except Exception as error:  # noqa: BLE001 - include line number for debugging
                raise ValueError(f"invalid JSONL sample at line {line_number}: {error}") from error
            if phase is not None and sample.observation.phase is not phase:
                continue
            samples.append(sample)
            if limit is not None and len(samples) >= limit:
                break
    return samples


def group_by_phase(
    samples: Iterable[SelfPlaySample],
) -> dict[Phase, list[SelfPlaySample]]:
    groups: dict[Phase, list[SelfPlaySample]] = {}
    for sample in samples:
        groups.setdefault(sample.observation.phase, []).append(sample)
    return groups


@dataclass
class ActionCapStats:
    """Statistics collected while capping the legal-action count."""

    truncated_samples: int = 0
    truncated_actions: int = 0
    max_actions_observed: int = 0
    kept_actions_total: int = 0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "truncated_samples": self.truncated_samples,
            "truncated_actions": self.truncated_actions,
            "max_actions_observed": self.max_actions_observed,
            "kept_actions_total": self.kept_actions_total,
        }


def cap_sample_actions(
    sample: SelfPlaySample,
    max_actions: int,
) -> tuple[SelfPlaySample, bool]:
    """Trim a sample to at most ``max_actions`` legal actions.

    The action selected by the policy target is always kept, so the training
    signal survives truncation. The remaining kept actions follow the original
    order, which keeps the result deterministic and reproducible.
    """

    actions = sample.observation.actions
    if len(actions) <= max_actions:
        return sample, False

    policy = sample.policy
    if len(policy) != len(actions):
        raise ValueError("policy length must match action count")

    target_index = max(range(len(policy)), key=lambda index: policy[index])
    keep = [target_index]
    for index in range(len(actions)):
        if index == target_index:
            continue
        if len(keep) >= max_actions:
            break
        keep.append(index)

    truncated_actions = sample.observation.actions
    kept_actions = tuple(truncated_actions[index] for index in keep)
    kept_policy = [float(policy[index]) for index in keep]

    capped = SelfPlaySample(
        observation=Observation(
            global_feats=sample.observation.global_feats,
            card_feats=sample.observation.card_feats,
            player_feats=sample.observation.player_feats,
            actions=kept_actions,
            phase=sample.observation.phase,
        ),
        policy=kept_policy,
        value=sample.value,
        score=sample.score,
        rank=sample.rank,
        identity=sample.identity,
        round_reward=sample.round_reward,
        step_reward=sample.step_reward,
    )
    return capped, True


def apply_action_cap(
    samples: Iterable[SelfPlaySample],
    max_actions: int | None,
) -> tuple[list[SelfPlaySample], ActionCapStats]:
    """Apply :func:`cap_sample_actions` to every sample."""

    stats = ActionCapStats()
    result: list[SelfPlaySample] = []
    for sample in samples:
        stats.max_actions_observed = max(
            stats.max_actions_observed,
            len(sample.observation.actions),
        )
        if max_actions is None or len(sample.observation.actions) <= max_actions:
            stats.kept_actions_total += len(sample.observation.actions)
            result.append(sample)
            continue
        capped, truncated = cap_sample_actions(sample, max_actions)
        if truncated:
            stats.truncated_samples += 1
            stats.truncated_actions += len(sample.observation.actions) - max_actions
            stats.kept_actions_total += max_actions
        result.append(capped)
    return result, stats

