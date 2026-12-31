"""Config-driven training loop with verification, checkpoints and dashboard."""

from __future__ import annotations

import faulthandler
import gc
import json
import random
import signal
import threading
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .benchmark import evaluate_offline, split_samples, verify_score
from .config import AppConfig, load_config
from .dashboard import DashboardState, MetricsDashboard
from .features import collate
from .losses import compute_loss
from .model import A3PolicyValueNet
from .model_server import ModelServer
from .runtime import RunLock, cuda_memory_mb, format_memory
from .schema import Phase
from .selfplay_data import (
    SelfPlaySample,
    apply_action_cap,
    group_by_phase,
    load_selfplay_jsonl,
)
from .strength_benchmark import run_strength_benchmark
from .verify import VerifyController


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rss_mb() -> float | None:
    """Best-effort resident memory; useful for diagnosing OOM kills."""
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) / 1024.0
    return None


def _fmt(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"


def _log_jsonl(handle, payload: dict) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    handle.flush()


def _action_buckets(
    samples: list[SelfPlaySample],
    bucket_size: int,
) -> list[list[SelfPlaySample]]:
    """Group samples into buckets with similar legal-action counts.

    Batching samples with a similar number of legal actions keeps the padded
    action dimension of a batch small, which is the main driver of GPU memory
    usage during training.
    """

    ordered = sorted(samples, key=lambda sample: len(sample.observation.actions))
    return [
        ordered[start:start + bucket_size]
        for start in range(0, len(ordered), bucket_size)
    ]


def _sample_batch(
    buckets: list[list[SelfPlaySample]],
    batch_size: int,
    rng: random.Random,
) -> list[SelfPlaySample]:
    """Pick one action-count bucket and sample a batch from it."""

    bucket = buckets[rng.randrange(len(buckets))]
    take = min(batch_size, len(bucket))
    return rng.sample(bucket, take)


def _phase_weights(
    train_groups: dict[Phase, list[SelfPlaySample]],
    min_share: float,
) -> list[float]:
    """按样本数给相位加权，并保证每个相位至少占 ``min_share``。"""

    total = sum(len(group) for group in train_groups.values())
    if total <= 0:
        return [1.0 for _ in train_groups]
    return [
        len(group) / total + min_share
        for group in train_groups.values()
    ]


def _scheduled_lr(
    base_lr: float,
    step: int,
    max_steps: int,
    warmup_steps: int,
    schedule: str,
    min_lr_ratio: float,
) -> float:
    """Warmup + cosine 衰减；constant 时只做 warmup。"""

    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    if schedule != "cosine" or max_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _save_checkpoint(
    path: Path,
    model: A3PolicyValueNet,
    config: AppConfig,
    *,
    step: int,
    score: float,
    offline: dict,
    strength: dict | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(config.model),
            "step": step,
            "verify_score": score,
            "offline": offline,
            "strength": strength,
            "training": asdict(config.training),
        },
        path,
    )


def _verify_metric_value(
    offline: dict,
    strength: dict | None,
    metric: str,
) -> float:
    if metric.startswith("strength."):
        if strength is None:
            raise ValueError(f"{metric} requires benchmark.strength_enabled=true")
        key = metric.split(".", 1)[1]
        value = strength.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"strength metric {key!r} is not numeric: {value!r}")
        return float(value)
    return verify_score(offline, metric)


def train_from_config(config_path: str | Path, *, keep_dashboard: bool = False) -> None:
    config = load_config(config_path)
    faulthandler.enable()
    torch.manual_seed(config.training.seed)
    random.seed(config.training.seed)

    device = config.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[train] CUDA is not available; falling back to CPU.")
        device = "cpu"
    if device == "cpu":
        try:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    use_amp = device == "cuda" and config.training.amp
    print(
        f"[train] torch={torch.__version__} threads={torch.get_num_threads()} "
        f"amp={use_amp} rss={_fmt(_rss_mb())}MB",
        flush=True,
    )

    if device == "cuda":
        memory = cuda_memory_mb()
        print(f"[train] {format_memory(memory)}", flush=True)
        min_free = config.training.min_free_vram_mb
        if memory is not None and memory["free_mb"] < min_free:
            raise SystemExit(
                f"[train] not enough free GPU memory: free={memory['free_mb']:.0f}MB "
                f"required={min_free}MB total={memory['total_mb']:.0f}MB. "
                "Close other GPU applications (or wait for the previous run to "
                "exit) and start training again."
            )

    samples = load_selfplay_jsonl(
        config.data,
        limit=config.training.max_samples,
    )
    samples, cap_stats = apply_action_cap(samples, config.training.max_actions)
    print(
        f"[train] loaded samples={len(samples)} rss={_fmt(_rss_mb())}MB",
        flush=True,
    )
    print(
        f"[train] action cap={config.training.max_actions} "
        f"max_actions_observed={cap_stats.max_actions_observed} "
        f"truncated_samples={cap_stats.truncated_samples} "
        f"truncated_actions={cap_stats.truncated_actions}",
        flush=True,
    )
    if len(samples) < 2:
        raise SystemExit(f"need at least 2 samples in {config.data}, got {len(samples)}")
    train_samples, holdout_samples = split_samples(
        samples,
        holdout_ratio=config.training.holdout_ratio,
        seed=config.training.seed,
        max_holdout=config.training.holdout_max_samples,
    )
    if not holdout_samples:
        raise SystemExit("holdout set is empty; increase data or holdout_ratio")
    train_groups = group_by_phase(train_samples)
    phases = list(train_groups)
    if not phases:
        raise SystemExit("no train phases available")

    bucket_size = max(config.training.batch_size * 4, 32)
    train_buckets: dict[Phase, list[list[SelfPlaySample]]] = {
        phase: _action_buckets(group, bucket_size)
        for phase, group in train_groups.items()
    }
    phase_weights = _phase_weights(train_groups, config.training.phase_min_share)
    holdout_samples.sort(key=lambda sample: len(sample.observation.actions))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.checkpoint_dir / f"{config.run_name}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = RunLock(config.checkpoint_dir / ".train.lock")
    try:
        lock.acquire(run_name=config.run_name)
    except RuntimeError as error:
        raise SystemExit(f"[train] {error}") from error
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    metrics_path = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"

    model = A3PolicyValueNet(config.model).to(device)
    if config.training.init_checkpoint:
        init_path = Path(config.training.init_checkpoint)
        payload = torch.load(init_path, map_location=device, weights_only=False)
        state_dict = payload.get("model", payload)
        model.load_state_dict(state_dict)
        print(f"[train] warm start from {init_path} (step={payload.get('step')})", flush=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(
        f"[train] model params={model.count_parameters():,} "
        f"rss={_fmt(_rss_mb())}MB {format_memory(cuda_memory_mb())}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_weights = config.loss
    rng = random.Random(config.training.seed)

    state = DashboardState({
        "run_name": config.run_name,
        "run_dir": str(run_dir),
        "status": "starting",
        "step": 0,
        "max_steps": config.training.max_steps,
        "lr": config.training.learning_rate,
        "best_score": None,
        "verify_metric": config.training.verify_metric,
        "verify_mode": config.training.verify_mode,
        "started_at": _now(),
        "offline": {},
        "strength": {},
        "last_train": {},
        "last_verify_at": None,
    })
    dashboard = MetricsDashboard(
        state,
        host=config.dashboard.host,
        port=config.dashboard.port,
        refresh_seconds=config.dashboard.refresh_seconds,
    )
    model_server = ModelServer(
        model,
        device=device,
        host=config.model_server.host,
        port=config.model_server.port,
    )
    strength_enabled = config.benchmark.strength_enabled
    dashboard_enabled = config.dashboard.enabled

    print(f"[train] run_dir={run_dir}")
    print(f"[train] samples train={len(train_samples)} holdout={len(holdout_samples)}")
    print(f"[train] phases={[phase.name.lower() for phase in phases]}")
    print(
        f"[train] max_steps={config.training.max_steps} "
        f"batch={config.training.batch_size} "
        f"eval_batch={config.training.eval_batch_size} "
        f"max_samples={config.training.max_samples} "
        f"log_every={config.training.log_every} "
        f"verify_interval={config.training.verify_interval} "
        f"device={device}",
        flush=True,
    )
    if dashboard_enabled:
        try:
            dashboard.start()
        except OSError as error:
            raise SystemExit(
                f"cannot start dashboard on {config.dashboard.host}:"
                f"{config.dashboard.port}: {error}"
            ) from error
    else:
        print("[train] dashboard disabled; printing metrics to this terminal.", flush=True)
    if strength_enabled:
        try:
            model_server.start()
        except OSError as error:
            dashboard.stop()
            raise SystemExit(
                f"cannot start model server on {config.model_server.host}:"
                f"{config.model_server.port}: {error}"
            ) from error

    controller = VerifyController(
        mode=config.training.verify_mode,
        patience=config.training.verify_patience,
        min_delta=config.training.min_delta,
        max_lr_drops=config.training.max_lr_drops,
        target_value=config.training.target_metric_value,
    )
    learning_rate = config.training.learning_rate
    lr_scale = 1.0
    stop_reason = "max_steps"
    last_offline: dict = {}
    last_strength: dict | None = None
    last_score: float | None = None
    step = 0

    stop_signal: int | None = None
    previous_handlers: dict[int, object] = {}

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_signal
        stop_signal = signum
        print(
            f"[train] received signal {signum}; stopping after current step",
            flush=True,
        )

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    state.update(status="running")
    try:
        with metrics_path.open("w", encoding="utf-8") as metrics_file:
            for step in range(1, config.training.max_steps + 1):
                if stop_signal is not None:
                    stop_reason = f"signal_{stop_signal}"
                    break
                if config.training.phase_sampling == "proportional":
                    phase = phases[
                        rng.choices(range(len(phases)), weights=phase_weights, k=1)[0]
                    ]
                else:
                    phase = phases[(step - 1) % len(phases)]
                learning_rate = _scheduled_lr(
                    config.training.learning_rate,
                    step,
                    config.training.max_steps,
                    config.training.warmup_steps,
                    config.training.lr_schedule,
                    config.training.min_lr_ratio,
                ) * lr_scale
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                buckets = train_buckets[phase]
                batch_samples = _sample_batch(
                    buckets,
                    config.training.batch_size,
                    rng,
                )
                take = len(batch_samples)
                if step == 1:
                    print(
                        f"[train] first batch phase={phase.name.lower()} "
                        f"batch={take} rss={_fmt(_rss_mb())}MB before_collate",
                        flush=True,
                    )
                batch = collate(
                    [sample.observation for sample in batch_samples],
                    policy_targets=[sample.policy for sample in batch_samples],
                    value_targets=[sample.value for sample in batch_samples],
                    score_targets=[sample.score for sample in batch_samples],
                    rank_targets=[sample.rank for sample in batch_samples],
                    identity_targets=np.stack(
                        [sample.identity for sample in batch_samples],
                        axis=0,
                    ),
                    round_reward_targets=[
                        sample.round_reward for sample in batch_samples
                    ],
                    step_reward_targets=[
                        sample.step_reward for sample in batch_samples
                    ],
                    device=device,
                )

                if step == 1:
                    print(
                        f"[train] first batch actions={batch.action_type.size(1)} "
                        f"rss={_fmt(_rss_mb())}MB after_collate",
                        flush=True,
                    )
                model.train()
                amp_context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if use_amp else nullcontext()
                )
                optimizer.zero_grad(set_to_none=True)
                with amp_context:
                    output = model(
                        batch.global_feats,
                        batch.card_feats,
                        batch.player_feats,
                        batch.action_type,
                        batch.action_card_mask,
                        batch.action_feats,
                        batch.phase,
                    )
                    loss, train_metrics = compute_loss(output, batch, loss_weights)
                if step == 1:
                    print(
                        f"[train] first forward rss={_fmt(_rss_mb())}MB",
                        flush=True,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if step == 1:
                    print(
                        f"[train] first backward rss={_fmt(_rss_mb())}MB",
                        flush=True,
                    )
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.training.grad_clip,
                )
                scaler.step(optimizer)
                scaler.update()

                rss_mb = _rss_mb()
                cuda_memory = cuda_memory_mb()
                step_record = {
                    "kind": "step",
                    "at": _now(),
                    "step": step,
                    "phase": phase.name.lower(),
                    "lr": learning_rate,
                    "rss_mb": rss_mb,
                    "batch_actions": int(batch.action_type.size(1)),
                    "cuda_alloc_mb": (
                        cuda_memory["allocated_mb"] if cuda_memory else None
                    ),
                    "cuda_reserved_mb": (
                        cuda_memory["reserved_mb"] if cuda_memory else None
                    ),
                    "cuda_max_alloc_mb": (
                        cuda_memory["max_allocated_mb"] if cuda_memory else None
                    ),
                    **train_metrics,
                }
                _log_jsonl(metrics_file, step_record)
                state.update(step=step, lr=learning_rate, last_train=step_record)

                if step % config.training.log_every == 0:
                    print(
                        f"[train] step={step}/{config.training.max_steps} "
                        f"phase={phase.name.lower()} "
                        f"loss={train_metrics['loss']:.4f} "
                        f"policy={train_metrics['policy']:.4f} "
                        f"value={train_metrics['value']:.4f} "
                        f"round_r={train_metrics['round_reward']:.4f} "
                        f"step_r={train_metrics['step_reward']:.4f} "
                        f"lr={learning_rate:.2e} "
                        f"actions={batch.action_type.size(1)} "
                        f"rss={_fmt(rss_mb)}MB "
                        f"{format_memory(cuda_memory)}",
                        flush=True,
                    )

                del batch, output, loss

                if step % config.training.verify_interval != 0 and step != config.training.max_steps:
                    continue

                print(
                    f"[verify] start step={step} holdout={len(holdout_samples)} "
                    f"eval_batch={config.training.eval_batch_size} "
                    f"rss={_fmt(_rss_mb())}MB",
                    flush=True,
                )
                model.eval()
                last_offline = evaluate_offline(
                    model,
                    holdout_samples,
                    batch_size=config.training.eval_batch_size,
                    device=device,
                )
                print(
                    f"[verify] offline done rss={_fmt(_rss_mb())}MB",
                    flush=True,
                )
                if strength_enabled:
                    last_strength = run_strength_benchmark(
                        model_url=config.benchmark.model_url,
                        games=config.benchmark.games,
                        target=config.benchmark.target,
                        max_rounds=config.benchmark.max_rounds,
                        timeout_sec=config.benchmark.timeout_sec,
                        seed=config.training.seed + step,
                    )
                    if "error" in last_strength:
                        print(f"[benchmark] strength error: {last_strength['error']}")
                gc.collect()
                last_score = _verify_metric_value(
                    last_offline,
                    last_strength,
                    config.training.verify_metric,
                )
                decision = controller.update(last_score)

                _save_checkpoint(
                    run_dir / "last.pt",
                    model,
                    config,
                    step=step,
                    score=last_score,
                    offline=last_offline,
                    strength=last_strength,
                )
                if decision.improved:
                    _save_checkpoint(
                        run_dir / "best.pt",
                        model,
                        config,
                        step=step,
                        score=last_score,
                        offline=last_offline,
                        strength=last_strength,
                    )

                verify_memory = cuda_memory_mb()
                verify_record = {
                    "kind": "verify",
                    "at": _now(),
                    "step": step,
                    "score": last_score,
                    "improved": decision.improved,
                    "reduce_lr": decision.reduce_lr,
                    "stop": decision.stop,
                    "reason": decision.reason,
                    "best_score": decision.best_score,
                    "patience": decision.patience,
                    "lr_drops": decision.lr_drops,
                    "lr": learning_rate,
                    "cuda_max_alloc_mb": (
                        verify_memory["max_allocated_mb"] if verify_memory else None
                    ),
                    "offline": last_offline,
                    "strength": last_strength,
                }
                _log_jsonl(metrics_file, verify_record)
                state.update(
                    step=step,
                    lr=learning_rate,
                    best_score=decision.best_score,
                    offline=last_offline,
                    strength=last_strength or {},
                    last_verify_at=verify_record["at"],
                    status="running",
                )

                overall = last_offline.get("overall", {})
                strength_text = ""
                if last_strength and "win_rate" in last_strength:
                    strength_text = (
                        f" win_rate={_fmt(last_strength.get('win_rate'))}"
                        f" top2={_fmt(last_strength.get('top2_rate'))}"
                        f" avg_rank={_fmt(last_strength.get('avg_rank'))}"
                        f" avg_score_diff={_fmt(last_strength.get('avg_score_diff'))}"
                    )
                print(
                    f"[verify] step={step} {config.training.verify_metric}={last_score:.4f} "
                    f"best={decision.best_score:.4f} "
                    f"top1={_fmt(overall.get('policy_top1'))} "
                    f"nll={_fmt(overall.get('policy_nll'))} "
                    f"value_mae={_fmt(overall.get('value_mae'))} "
                    f"round_mae={_fmt(overall.get('round_reward_mae'))} "
                    f"step_mae={_fmt(overall.get('step_reward_mae'))} "
                    f"score_mae={_fmt(overall.get('score_mae'))} "
                    f"rank_acc={_fmt(overall.get('rank_acc'))} "
                    f"identity_acc={_fmt(overall.get('identity_acc'))}"
                    f"{strength_text} "
                    f"rss={_fmt(_rss_mb())}MB "
                    f"reason={decision.reason}",
                    flush=True,
                )

                if decision.reduce_lr:
                    lr_scale *= config.training.lr_decay_factor
                    learning_rate = _scheduled_lr(
                        config.training.learning_rate,
                        step,
                        config.training.max_steps,
                        config.training.warmup_steps,
                        config.training.lr_schedule,
                        config.training.min_lr_ratio,
                    ) * lr_scale
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate
                    print(f"[verify] reduce lr to {learning_rate:.2e}")
                if decision.stop:
                    stop_reason = decision.reason
                    break

            # Final checkpoint and summary.
            if step > 0:
                _save_checkpoint(
                    run_dir / "last.pt",
                    model,
                    config,
                    step=step,
                    score=last_score or 0.0,
                    offline=last_offline,
                    strength=last_strength,
                )
            final_memory = cuda_memory_mb()
            summary = {
                "run_name": config.run_name,
                "run_dir": str(run_dir),
                "status": "completed" if stop_reason == "max_steps" else "stopped",
                "stop_reason": stop_reason,
                "steps": step,
                "max_steps": config.training.max_steps,
                "best_score": controller.best_score,
                "final_score": last_score,
                "lr": learning_rate,
                "verify_metric": config.training.verify_metric,
                "action_cap": config.training.max_actions,
                "action_cap_stats": cap_stats.as_dict(),
                "cuda_max_alloc_mb": (
                    final_memory["max_allocated_mb"] if final_memory else None
                ),
                "offline": last_offline,
                "strength": last_strength,
                "finished_at": _now(),
            }
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            state.update(
                status=summary["status"],
                stop_reason=stop_reason,
                best_score=controller.best_score,
                finished_at=summary["finished_at"],
                summary=summary,
            )
            print(
                f"[train] finished status={summary['status']} "
                f"reason={stop_reason} steps={step} run_dir={run_dir}",
                flush=True,
            )
            print(
                f"[train] metrics={metrics_path} summary={summary_path}",
                flush=True,
            )
            if dashboard_enabled:
                print(
                    f"[dashboard] http://{config.dashboard.host}:{config.dashboard.port}/",
                    flush=True,
                )
            else:
                print("[train] dashboard disabled; no port was opened.", flush=True)

            if dashboard_enabled and (keep_dashboard or config.dashboard.keep_alive):
                print("[dashboard] keep-alive enabled; Ctrl-C to exit.", flush=True)
                try:
                    while stop_signal is None:
                        threading.Event().wait(1.0)
                except KeyboardInterrupt:
                    pass
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        error_memory = cuda_memory_mb()
        state.update(status="error", error=message)
        try:
            error_summary = {
                "run_name": config.run_name,
                "run_dir": str(run_dir),
                "status": "error",
                "error": message,
                "steps": step,
                "max_steps": config.training.max_steps,
                "stop_reason": f"error_{type(error).__name__}",
                "action_cap": config.training.max_actions,
                "action_cap_stats": cap_stats.as_dict(),
                "cuda": error_memory,
                "finished_at": _now(),
            }
            summary_path.write_text(
                json.dumps(error_summary, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except Exception:
            pass
        print(f"[train] ERROR {message}", flush=True)
        print(f"[train] {format_memory(error_memory)}", flush=True)
        raise
    finally:
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError, TypeError):
                pass
        if strength_enabled:
            model_server.stop()
        dashboard.stop()
        lock.release()
