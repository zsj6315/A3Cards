"""A3 Cards Python training package.

The heavy modules (torch, numpy) are imported lazily: the strength-evaluation
scripts only need the statistics helpers, and loading torch in every one of
them costs ~500 MB of RAM per process -- enough to exhaust the commit limit
when several shards run in parallel.
"""

from typing import Any

_LAZY: dict[str, tuple[str, str]] = {
    "Batch": (".features", "Batch"),
    "collate": (".features", "collate"),
    "single_action_batch": (".features", "single_action_batch"),
    "LossWeights": (".losses", "LossWeights"),
    "compute_loss": (".losses", "compute_loss"),
    "A3PolicyValueNet": (".model", "A3PolicyValueNet"),
    "ModelConfig": (".model", "ModelConfig"),
    "ModelOutput": (".model", "ModelOutput"),
    "masked_softmax": (".model", "masked_softmax"),
    "GameEnv": (".pimc", "GameEnv"),
    "PIMCConfig": (".pimc", "PIMCConfig"),
    "PIMCPlanner": (".pimc", "PIMCPlanner"),
    "Action": (".schema", "Action"),
    "ActionType": (".schema", "ActionType"),
    "Observation": (".schema", "Observation"),
    "Phase": (".schema", "Phase"),
    "ACTION_FEAT_DIM": (".schema", "ACTION_FEAT_DIM"),
    "CARD_FEAT_DIM": (".schema", "CARD_FEAT_DIM"),
    "CARD_IDS": (".schema", "CARD_IDS"),
    "GLOBAL_FEAT_DIM": (".schema", "GLOBAL_FEAT_DIM"),
    "PLAYER_FEAT_DIM": (".schema", "PLAYER_FEAT_DIM"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    from importlib import import_module

    module = import_module(module_name, __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


__all__ = sorted(_LAZY)
