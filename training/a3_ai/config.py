"""Configuration loading for server-side training runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .losses import LossWeights
from .model import ModelConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DashboardConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765
    refresh_seconds: int = 5
    keep_alive: bool = False


@dataclass(frozen=True)
class ModelServerConfig:
    host: str = "127.0.0.1"
    port: int = 8766


@dataclass(frozen=True)
class BenchmarkConfig:
    model_url: str = ""
    games: int = 8
    target: int = 5
    max_rounds: int = 8
    timeout_sec: int = 300
    strength_enabled: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 200
    batch_size: int = 8
    eval_batch_size: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 0
    log_every: int = 10
    verify_interval: int = 20
    verify_patience: int = 3
    min_delta: float = 0.001
    verify_metric: str = "policy_top1"
    verify_mode: str = "max"
    target_metric_value: float | None = None
    lr_decay_factor: float = 0.5
    max_lr_drops: int = 2
    holdout_ratio: float = 0.2
    holdout_max_samples: int = 2000
    max_samples: int | None = None
    max_actions: int | None = None
    min_free_vram_mb: int = 2048
    """学习率调度：constant（默认）或 cosine（warmup + 余弦衰减）。"""
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    """相位采样：proportional 按样本数加权，round_robin 为旧的均分轮转。"""
    phase_sampling: str = "proportional"
    phase_min_share: float = 0.01
    """可选：从已有 checkpoint 热启动（结构必须一致）。"""
    init_checkpoint: str | None = None


@dataclass(frozen=True)
class AppConfig:
    run_name: str
    data: Path
    checkpoint_dir: Path
    device: str
    model: ModelConfig
    loss: LossWeights
    training: TrainingConfig
    benchmark: BenchmarkConfig
    dashboard: DashboardConfig
    model_server: ModelServerConfig


def _resolve_path(value: str | None, default: str) -> Path:
    path = Path(value or default)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _port(value: int, name: str) -> int:
    if not 1 <= int(value) <= 65535:
        raise ValueError(f"{name} must be in 1..65535, got {value}")
    return int(value)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))

    model = ModelConfig(**raw.get("model", {}))
    loss = LossWeights(**raw.get("loss", {}))
    training = TrainingConfig(**raw.get("training", {}))
    if training.init_checkpoint:
        training = replace(
            training,
            init_checkpoint=str(_resolve_path(training.init_checkpoint, "")),
        )
    benchmark = BenchmarkConfig(**raw.get("benchmark", {}))
    dashboard = DashboardConfig(**raw.get("dashboard", {}))
    model_server = ModelServerConfig(**raw.get("model_server", {}))

    if training.max_steps <= 0:
        raise ValueError("training.max_steps must be positive")
    if training.batch_size <= 0:
        raise ValueError("training.batch_size must be positive")
    if training.eval_batch_size <= 0:
        raise ValueError("training.eval_batch_size must be positive")
    if training.verify_interval <= 0:
        raise ValueError("training.verify_interval must be positive")
    if training.verify_patience <= 0:
        raise ValueError("training.verify_patience must be positive")
    if training.max_samples is not None and training.max_samples <= 0:
        raise ValueError("training.max_samples must be positive or null")
    if training.max_actions is not None and training.max_actions <= 0:
        raise ValueError("training.max_actions must be positive or null")
    if training.min_free_vram_mb < 0:
        raise ValueError("training.min_free_vram_mb must not be negative")
    if training.verify_mode not in {"max", "min"}:
        raise ValueError("training.verify_mode must be 'max' or 'min'")
    if training.lr_schedule not in {"constant", "cosine"}:
        raise ValueError("training.lr_schedule must be 'constant' or 'cosine'")
    if training.phase_sampling not in {"proportional", "round_robin"}:
        raise ValueError("training.phase_sampling must be 'proportional' or 'round_robin'")
    if training.warmup_steps < 0:
        raise ValueError("training.warmup_steps must not be negative")
    if not 0.0 <= training.min_lr_ratio <= 1.0:
        raise ValueError("training.min_lr_ratio must be in [0, 1]")
    if not 0.0 <= training.phase_min_share < 1.0:
        raise ValueError("training.phase_min_share must be in [0, 1)")
    if not 0.0 < training.holdout_ratio < 1.0:
        raise ValueError("training.holdout_ratio must be in (0, 1)")
    if benchmark.games <= 0:
        raise ValueError("benchmark.games must be positive")
    if benchmark.timeout_sec <= 0:
        raise ValueError("benchmark.timeout_sec must be positive")

    _port(dashboard.port, "dashboard.port")
    _port(model_server.port, "model_server.port")
    if dashboard.port == model_server.port:
        raise ValueError("dashboard.port and model_server.port must differ")

    if not benchmark.model_url:
        benchmark = replace(
            benchmark,
            model_url=f"http://{model_server.host}:{model_server.port}/predict",
        )

    return AppConfig(
        run_name=str(raw.get("run_name", "a3-ai-dev")),
        data=_resolve_path(raw.get("data"), "training/data/selfplay.jsonl"),
        checkpoint_dir=_resolve_path(raw.get("checkpoint_dir"), "training/runs"),
        device=str(raw.get("device", "cpu")),
        model=model,
        loss=loss,
        training=training,
        benchmark=benchmark,
        dashboard=dashboard,
        model_server=model_server,
    )
