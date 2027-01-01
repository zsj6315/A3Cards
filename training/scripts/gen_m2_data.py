"""Generate the M2 (on-policy search-improvement) dataset in parallel.

Every worker runs ``training/bridge/searchSelfplay.ts`` with its own seed
against one shared model service; the shards are concatenated afterwards.

Example:
    python training/scripts/gen_m2_data.py \
        --checkpoint training/runs/a3-ai-v4-search-20270101-111009/best.pt \
        --workers 4 --max-samples 40000 --out training/data/m2_v1.jsonl
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.scripts.port_utils import resolve_port  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def tsx_prefix() -> list[str]:
    npx = shutil.which("npx")
    if npx:
        return [npx, "tsx"]
    node = shutil.which("node")
    cli = PROJECT_ROOT / "node_modules" / "tsx" / "dist" / "cli.mjs"
    if node and cli.exists():
        return [node, str(cli)]
    raise SystemExit("neither npx nor node_modules/tsx was found")


def wait_for_health(url: str, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except Exception as error:  # noqa: BLE001 - retry until the server is up
            last_error = error
        time.sleep(0.5)
    raise SystemExit(f"model server did not become healthy: {last_error}")


def run_worker(
    index: int,
    *,
    model_url: str,
    seed: int,
    matches: int,
    max_samples: int,
    target: int,
    max_rounds: int,
    rollouts: int,
    max_candidates: int,
    max_actions: int,
    temperature: float,
    teacher_mix: float,
    min_margin: float,
    prior_weight: float,
    behavior: str,
    teacher: str,
    rollout_policy: str,
    rollout_model_calls: int,
    out_dir: Path,
) -> Path:
    out_path = out_dir / f"part{index}.jsonl"
    command = [
        *tsx_prefix(),
        "training/bridge/searchSelfplay.ts",
        "--model-url", model_url,
        "--behavior", behavior,
        "--teacher", teacher,
        "--rollout-policy", rollout_policy,
        "--rollout-model-calls", str(rollout_model_calls),
        "--matches", str(matches),
        "--max-samples", str(max_samples),
        "--target", str(target),
        "--max-rounds", str(max_rounds),
        "--rollouts", str(rollouts),
        "--max-candidates", str(max_candidates),
        "--max-actions", str(max_actions),
        "--temperature", str(temperature),
        "--teacher-mix", str(teacher_mix),
        "--min-margin", str(min_margin),
        "--prior-weight", str(prior_weight),
        "--seed", str(seed),
        "--out", str(out_path),
    ]
    print(f"[gen] worker {index}: seed={seed} out={out_path}", flush=True)
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(f"worker {index} failed with exit {result.returncode}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--matches", type=int, default=400)
    parser.add_argument("--max-samples", type=int, default=10000,
                        help="samples per worker")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--rollouts", type=int, default=6)
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--max-actions", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--teacher-mix", type=float, default=0.2)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--prior-weight", type=float, default=0.15)
    parser.add_argument("--behavior", default="model-search")
    parser.add_argument("--teacher", default="model")
    parser.add_argument("--rollout-policy", default="teacher")
    parser.add_argument(
        "--rollout-model-calls",
        type=int,
        default=3,
        help="每个确定化世界里允许模型决策的次数（rollout 基础策略为模型时生效）",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--model-url",
        default="",
        help="use an already running model service instead of starting one",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir.parent / f"{out_dir.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    if args.model_url:
        model_url = args.model_url
        server = None
        print(f"[gen] using existing model service {model_url}", flush=True)
    else:
        port = resolve_port(args.port)
        server_command = [
            sys.executable,
            "-m",
            "training.scripts.serve_model",
            "--checkpoint",
            args.checkpoint,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
        ]
        print(f"[gen] model server port={port}", flush=True)
        server = subprocess.Popen(server_command, cwd=PROJECT_ROOT)
        wait_for_health(f"http://127.0.0.1:{port}/health")
        model_url = f"http://127.0.0.1:{port}/predict"

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [
                pool.submit(
                    run_worker,
                    index,
                    model_url=model_url,
                    seed=args.seed_base + index * 101,
                    matches=args.matches,
                    max_samples=args.max_samples,
                    target=args.target,
                    max_rounds=args.max_rounds,
                    rollouts=args.rollouts,
                    max_candidates=args.max_candidates,
                    max_actions=args.max_actions,
                    temperature=args.temperature,
                    teacher_mix=args.teacher_mix,
                    min_margin=args.min_margin,
                    prior_weight=args.prior_weight,
                    behavior=args.behavior,
                    teacher=args.teacher,
                    rollout_policy=args.rollout_policy,
                    rollout_model_calls=args.rollout_model_calls,
                    out_dir=parts_dir,
                )
                for index in range(args.workers)
            ]
            parts = [future.result() for future in futures]
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()

    concat = subprocess.run(
        [
            sys.executable,
            "training/scripts/concat_jsonl.py",
            "--out",
            str(out_dir),
            *[str(part) for part in parts],
        ],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if concat.returncode != 0:
        raise SystemExit(f"concat failed with exit {concat.returncode}")


if __name__ == "__main__":
    main()
