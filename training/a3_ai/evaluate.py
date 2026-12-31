"""Evaluate a saved checkpoint with offline and strength benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .benchmark import evaluate_offline, split_samples
from .config import load_config
from .model import A3PolicyValueNet, ModelConfig
from .model_server import ModelServer
from .selfplay_data import apply_action_cap, load_selfplay_jsonl
from .strength_benchmark import run_strength_benchmark


def _load_checkpoint(path: str | Path, device: torch.device) -> tuple[A3PolicyValueNet, dict]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    model_config = ModelConfig(**checkpoint["model_config"])
    model = A3PolicyValueNet(model_config)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing:
        print(f"[eval] warning: missing keys (old checkpoint?): {missing[:8]}...")
    if unexpected:
        print(f"[eval] warning: unexpected keys: {unexpected[:8]}...")
    model.to(device)
    model.eval()
    return model, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an A3 checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="training/configs/train.server.cli.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-port", type=int, default=8776)
    parser.add_argument("--skip-strength", action="store_true")
    parser.add_argument("--strength-games", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    device_name = args.device or config.device
    if device_name == "cuda" and not torch.cuda.is_available():
        print("[eval] CUDA not available; using CPU.")
        device_name = "cpu"
    device = torch.device(device_name)

    model, checkpoint = _load_checkpoint(args.checkpoint, device)
    print(
        f"[eval] checkpoint={args.checkpoint} step={checkpoint.get('step')} "
        f"params={model.count_parameters():,} device={device}"
    )

    samples = load_selfplay_jsonl(
        config.data,
        limit=config.training.max_samples,
    )
    samples, cap_stats = apply_action_cap(samples, config.training.max_actions)
    print(
        f"[eval] action cap={config.training.max_actions} "
        f"truncated_samples={cap_stats.truncated_samples} "
        f"max_actions_observed={cap_stats.max_actions_observed}"
    )
    _, holdout = split_samples(
        samples,
        holdout_ratio=config.training.holdout_ratio,
        seed=config.training.seed,
        max_holdout=config.training.holdout_max_samples,
    )
    if not holdout:
        raise SystemExit("holdout set is empty")
    holdout.sort(key=lambda sample: len(sample.observation.actions))

    offline = evaluate_offline(
        model,
        holdout,
        batch_size=config.training.eval_batch_size,
        device=device,
    )
    overall = offline.get("overall", {})
    print(
        f"[eval] offline samples={offline.get('samples')} "
        f"policy_top1={overall.get('policy_top1')} "
        f"policy_nll={overall.get('policy_nll')} "
        f"value_mae={overall.get('value_mae')} "
        f"round_reward_mae={overall.get('round_reward_mae')} "
        f"step_reward_mae={overall.get('step_reward_mae')} "
        f"score_mae={overall.get('score_mae')} "
        f"rank_acc={overall.get('rank_acc')} "
        f"identity_acc={overall.get('identity_acc')}"
    )
    for phase, metrics in (offline.get("by_phase") or {}).items():
        print(f"[eval]   {phase}: {json.dumps(metrics, ensure_ascii=False)}")

    strength = None
    if not args.skip_strength:
        games = args.strength_games or config.benchmark.games
        server = ModelServer(
            model,
            device=device,
            host="127.0.0.1",
            port=args.model_port,
        )
        try:
            server.start()
            strength = run_strength_benchmark(
                model_url=f"http://127.0.0.1:{args.model_port}/predict",
                games=games,
                target=config.benchmark.target,
                max_rounds=config.benchmark.max_rounds,
                timeout_sec=config.benchmark.timeout_sec,
                seed=config.training.seed + int(checkpoint.get("step", 0)),
            )
        finally:
            server.stop()
        print(f"[eval] strength={json.dumps(strength, ensure_ascii=False)}")

    result = {
        "checkpoint": str(args.checkpoint),
        "step": checkpoint.get("step"),
        "offline": offline,
        "strength": strength,
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
