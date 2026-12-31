"""Verification/early-stopping controller.

The controller turns a scalar verification metric into one of:
- keep training;
- reduce learning rate and continue;
- stop (target reached or patience exhausted).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VerifyDecision:
    improved: bool
    reduce_lr: bool
    stop: bool
    reason: str
    best_score: float
    patience: int
    lr_drops: int


class VerifyController:
    def __init__(
        self,
        *,
        mode: str = "max",
        patience: int = 3,
        min_delta: float = 0.001,
        max_lr_drops: int = 2,
        target_value: float | None = None,
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        if patience <= 0:
            raise ValueError("patience must be positive")
        self.mode = mode
        self.patience_limit = patience
        self.min_delta = min_delta
        self.max_lr_drops = max_lr_drops
        self.target_value = target_value
        self.best_score: float | None = None
        self.patience = 0
        self.lr_drops = 0

    def _is_better(self, score: float, best: float) -> bool:
        if self.mode == "max":
            return score > best + self.min_delta
        return score < best - self.min_delta

    def _target_reached(self, score: float) -> bool:
        if self.target_value is None:
            return False
        if self.mode == "max":
            return score >= self.target_value
        return score <= self.target_value

    def update(self, score: float) -> VerifyDecision:
        if self.best_score is None or self._is_better(score, self.best_score):
            self.best_score = score
            self.patience = 0
            improved = True
        else:
            self.patience += 1
            improved = False

        if self._target_reached(score):
            return VerifyDecision(
                improved=improved,
                reduce_lr=False,
                stop=True,
                reason="target_metric_reached",
                best_score=self.best_score,
                patience=self.patience,
                lr_drops=self.lr_drops,
            )

        if self.patience >= self.patience_limit:
            if self.lr_drops < self.max_lr_drops:
                self.lr_drops += 1
                self.patience = 0
                return VerifyDecision(
                    improved=improved,
                    reduce_lr=True,
                    stop=False,
                    reason="patience_lr_reduce",
                    best_score=self.best_score,
                    patience=self.patience,
                    lr_drops=self.lr_drops,
                )
            return VerifyDecision(
                improved=improved,
                reduce_lr=False,
                stop=True,
                reason="verify_patience_exhausted",
                best_score=self.best_score,
                patience=self.patience,
                lr_drops=self.lr_drops,
            )

        return VerifyDecision(
            improved=improved,
            reduce_lr=False,
            stop=False,
            reason="continue",
            best_score=self.best_score,
            patience=self.patience,
            lr_drops=self.lr_drops,
        )
