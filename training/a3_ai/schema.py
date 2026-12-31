"""A3 Cards observation/action schema shared by the Python model.

This module intentionally contains no game rules. The TypeScript engine (or a
validated simulator) is responsible for producing legal actions and a
cheating-free observation. The Python side only encodes those objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, Sequence

import numpy as np


class Phase(IntEnum):
    PLAY = 0
    RETURN = 1
    PICK = 2
    REVEAL = 3


class ActionType(IntEnum):
    PLAY = 0
    PASS = 1
    RETURN = 2
    PICK = 3
    REVEAL = 4
    DECLINE_REVEAL = 5


NUM_ACTION_TYPES = len(ActionType)

RANKS: tuple[str, ...] = (
    "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "3",
)
SUITS: tuple[str, ...] = ("D", "C", "H", "S")
# Keep this order in sync with the TypeScript bridge (src/game DECK order:
# rank-major, then suit). Card order is arbitrary for the model as long as
# observations and action masks use the same index.
CARD_IDS: tuple[str, ...] = tuple(
    f"{suit}-{rank}" for rank in RANKS for suit in SUITS
)
CARD_TO_INDEX: dict[str, int] = {card: index for index, card in enumerate(CARD_IDS)}
RANK_TO_INDEX: dict[str, int] = {rank: index for index, rank in enumerate(RANKS)}
SUIT_TO_INDEX: dict[str, int] = {suit: index for index, suit in enumerate(SUITS)}

# Card feature layout:
#   0..12   rank one-hot
#   13..16  suit one-hot
#   17..22  zone one-hot: own, played, trick, return pool, tribute, unknown
#   23..27  owner one-hot: unknown, seat 0, seat 1, seat 2, seat 3
#   28      identity card (♠A / ♠3)
#   29      ♦4
#   30      control card (2 / 3)
#   31      high card (A / K)
CARD_FEAT_DIM = 32

# Player feature layout (reserved low dimensions keep the model configurable).
PLAYER_FEAT_DIM = 24

# Global feature layout is game-adapter defined; 48 is a practical default.
GLOBAL_FEAT_DIM = 48

# Action feature layout:
#   0..7    combo kind one-hot
#   8       size / 5
#   9       class rank / 8
#   10      representative rank / 16
#   11      representative suit / 4
#   12      beats last play
#   13      cards used / 13
#   14      remaining hand / 13
#   15      pass
#   16      return
#   17      pick
#   18      reveal
#   19      decline reveal
#   20      structure delta / 50
#   21      control cost / 50
#   22      breaks existing structure
#   23      identity card used
#   24      ♦4 used
ACTION_FEAT_DIM = 25

COMBO_KINDS: tuple[str, ...] = (
    "single",
    "pair",
    "triple",
    "straight",
    "flush",
    "full-house",
    "bomb",
    "straight-flush",
)
COMBO_KIND_TO_INDEX: dict[str, int] = {
    kind: index for index, kind in enumerate(COMBO_KINDS)
}


@dataclass(frozen=True)
class Action:
    """One legal decision produced by the game engine."""

    type: ActionType
    card_ids: tuple[str, ...] = ()
    feats: np.ndarray = field(
        default_factory=lambda: np.zeros(ACTION_FEAT_DIM, dtype=np.float32)
    )
    legal: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "card_ids", tuple(self.card_ids))
        object.__setattr__(
            self,
            "feats",
            np.asarray(self.feats, dtype=np.float32),
        )
        if self.feats.shape != (ACTION_FEAT_DIM,):
            raise ValueError(
                f"action feats must have shape ({ACTION_FEAT_DIM},), got {self.feats.shape}"
            )
        unknown = [card for card in self.card_ids if card not in CARD_TO_INDEX]
        if unknown:
            raise ValueError(f"unknown card ids in action: {unknown}")


@dataclass(frozen=True)
class Observation:
    """Everything a player is allowed to know at one decision point."""

    global_feats: np.ndarray
    card_feats: np.ndarray
    player_feats: np.ndarray
    actions: tuple[Action, ...]
    phase: Phase

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "global_feats",
            np.asarray(self.global_feats, dtype=np.float32),
        )
        object.__setattr__(
            self,
            "card_feats",
            np.asarray(self.card_feats, dtype=np.float32),
        )
        object.__setattr__(
            self,
            "player_feats",
            np.asarray(self.player_feats, dtype=np.float32),
        )
        object.__setattr__(self, "actions", tuple(self.actions))

        if self.global_feats.shape != (GLOBAL_FEAT_DIM,):
            raise ValueError(
                f"global_feats must be ({GLOBAL_FEAT_DIM},), got {self.global_feats.shape}"
            )
        if self.card_feats.shape != (len(CARD_IDS), CARD_FEAT_DIM):
            raise ValueError(
                f"card_feats must be ({len(CARD_IDS)}, {CARD_FEAT_DIM}), "
                f"got {self.card_feats.shape}"
            )
        if self.player_feats.shape != (4, PLAYER_FEAT_DIM):
            raise ValueError(
                f"player_feats must be (4, {PLAYER_FEAT_DIM}), "
                f"got {self.player_feats.shape}"
            )
        if not self.actions:
            raise ValueError("observation must contain at least one legal action")


def make_card_features(
    *,
    own_hand: Iterable[str] = (),
    played_by: dict[str, int] | None = None,
    current_trick: Iterable[str] = (),
    return_pool: Iterable[str] = (),
    tribute: Iterable[str] = (),
    known_owner: dict[str, int] | None = None,
) -> np.ndarray:
    """Build the 52 x CARD_FEAT_DIM tensor from public/own-only information."""

    own = set(own_hand)
    trick = set(current_trick)
    pool = set(return_pool)
    tribute_cards = set(tribute)
    played = played_by or {}
    owners = known_owner or {}
    feats = np.zeros((len(CARD_IDS), CARD_FEAT_DIM), dtype=np.float32)

    for index, card_id in enumerate(CARD_IDS):
        suit, rank = card_id.split("-")
        feats[index, RANK_TO_INDEX[rank]] = 1.0
        feats[index, len(RANKS) + SUIT_TO_INDEX[suit]] = 1.0

        zone_offset = len(RANKS) + len(SUITS)
        zones: list[int] = []
        if card_id in own:
            zones.append(zone_offset + 0)
        if card_id in played:
            zones.append(zone_offset + 1)
        if card_id in trick:
            zones.append(zone_offset + 2)
        if card_id in pool:
            zones.append(zone_offset + 3)
        if card_id in tribute_cards:
            zones.append(zone_offset + 4)
        if not zones:
            zones.append(zone_offset + 5)
        for zone in zones:
            feats[index, zone] = 1.0

        owner_offset = zone_offset + 6  # 23
        owner = owners.get(card_id)
        if owner is None and card_id in played:
            owner = played[card_id]
        if owner is None or owner < 0 or owner > 3:
            feats[index, owner_offset + 0] = 1.0
        else:
            feats[index, owner_offset + 1 + owner] = 1.0

        feats[index, 28] = 1.0 if card_id in {"S-A", "S-3"} else 0.0
        feats[index, 29] = 1.0 if card_id == "D-4" else 0.0
        feats[index, 30] = 1.0 if rank in {"2", "3"} else 0.0
        feats[index, 31] = 1.0 if rank in {"A", "K"} else 0.0

    return feats


def make_action_features(
    *,
    action_type: ActionType,
    kind: str | None = None,
    size: int = 0,
    class_rank: int = 0,
    rep_rank: int = 0,
    rep_suit: int = 0,
    beats_last: bool = False,
    cards_used: int = 0,
    remaining_count: int = 0,
    structure_delta: float = 0.0,
    control_cost: float = 0.0,
    breaks_structure: bool = False,
    identity_card_used: bool = False,
    diamond_four_used: bool = False,
) -> np.ndarray:
    """Build the ACTION_FEAT_DIM vector for one legal action."""

    feats = np.zeros(ACTION_FEAT_DIM, dtype=np.float32)
    if kind is not None:
        feats[COMBO_KIND_TO_INDEX[kind]] = 1.0
    feats[8] = size / 5.0
    feats[9] = class_rank / 8.0
    feats[10] = rep_rank / 16.0
    feats[11] = rep_suit / 4.0
    feats[12] = 1.0 if beats_last else 0.0
    feats[13] = cards_used / 13.0
    feats[14] = remaining_count / 13.0
    feats[15] = 1.0 if action_type is ActionType.PASS else 0.0
    feats[16] = 1.0 if action_type is ActionType.RETURN else 0.0
    feats[17] = 1.0 if action_type is ActionType.PICK else 0.0
    feats[18] = 1.0 if action_type is ActionType.REVEAL else 0.0
    feats[19] = 1.0 if action_type is ActionType.DECLINE_REVEAL else 0.0
    feats[20] = float(np.clip(structure_delta / 50.0, -1.0, 1.0))
    feats[21] = float(np.clip(control_cost / 50.0, 0.0, 1.0))
    feats[22] = 1.0 if breaks_structure else 0.0
    feats[23] = 1.0 if identity_card_used else 0.0
    feats[24] = 1.0 if diamond_four_used else 0.0
    return feats


def make_player_features(
    *,
    seat: int,
    hand_count: int,
    score: int,
    target: int,
    finished: bool,
    place: int | None,
    is_self: bool,
    relation: str,
    is_solo: bool,
    solo_revealed: bool,
    passed: bool,
    is_ai: bool,
    connected: bool,
    identity_label: str = "unknown",
) -> np.ndarray:
    """Build the PLAYER_FEAT_DIM vector for one seat."""

    feats = np.zeros(PLAYER_FEAT_DIM, dtype=np.float32)
    if 0 <= seat < 4:
        feats[seat] = 1.0
    feats[4] = min(max(hand_count, 0), 13) / 13.0
    feats[5] = min(max(score / max(target, 1), 0.0), 1.0)
    feats[6] = 1.0 if finished else 0.0
    feats[7] = 0.0 if place is None else min(max(place, 1), 4) / 4.0
    feats[8] = 1.0 if is_self else 0.0
    feats[9] = 1.0 if relation == "teammate" else 0.0
    feats[10] = 1.0 if relation == "enemy" else 0.0
    feats[11] = 1.0 if relation == "unknown" else 0.0
    feats[12] = 1.0 if is_solo else 0.0
    feats[13] = 1.0 if solo_revealed else 0.0
    feats[14] = 1.0 if passed else 0.0
    feats[15] = 1.0 if is_ai else 0.0
    feats[16] = 1.0 if connected else 0.0
    labels = {"unknown": 17, "own": 18, "enemy": 19, "solo": 20}
    feats[labels.get(identity_label, 17)] = 1.0
    return feats


def make_batch_actions(actions: Sequence[Action]) -> tuple[Action, ...]:
    """Small convenience for callers that build actions lazily."""

    return tuple(actions)
