"""Run the paired strength comparison as a parallel suite.

A single model server is started for the whole suite (one CUDA context), and
each ``games:seed`` entry of the plan runs the TypeScript harness in its own
process against that shared server. The per-shard result files are then pooled
with ``summarize_strength_runs.py``, which keeps the comparison paired (same
seed, same seat, same deck).

Example:
    python training/scripts/run_strength_suite.py \
        --checkpoint training/runs/a3-ai-v4-search-20270101-111009/best.pt \
        --plan 40:150,160:777,120:11,120:22,120:33,120:44,120:55 \
        --tag v4net --out-dir training/strength
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.scripts.port_utils import resolve_port  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_plan(text: str) -> list[tuple[int, int]]:
    plan: list[tuple[int, int]] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise SystemExit(f"bad plan entry {chunk!r}, expected <games>:<seed>")
        games_text, seed_text = chunk.split(":", 1)
        plan.append((int(games_text), int(seed_text)))
    if not plan:
        raise SystemExit("--plan must contain at least one <games>:<seed> entry")
    return plan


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


def run_shard(
    index: int,
    games: int,
    seed: int,
    *,
    model_url: str,
    tag: str,
    out_dir: Path,
    target: int,
    max_rounds: int,
    search_rollouts: int,
    search_topk: int,
    search_prior: float,
    search_max_actions: int,
) -> Path:
    out_path = out_dir / f"{tag}_seed{seed}.json"
    command = [
        sys.executable,
        "training/scripts/compare_strength.py",
        "--model-url",
        model_url,
        "--games",
        str(games),
        "--target",
        str(target),
        "--max-rounds",
        str(max_rounds),
        "--seeds",
        str(seed),
        "--out",
        str(out_path),
    ]
    if search_rollouts > 0:
        command.extend([
            "--search-rollouts",
            str(search_rollouts),
            "--search-topk",
            str(search_topk),
            "--search-prior",
            str(search_prior),
            "--search-max-actions",
            str(search_max_actions),
        ])
    print(f"[suite] shard {index}: games={games} seed={seed}", flush=True)
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(f"shard {index} (seed {seed}) failed with exit {result.returncode}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--plan", required=True, help="comma separated <games>:<seed> entries")
    parser.add_argument("--tag", required=True, help="prefix for the result files")
    parser.add_argument("--out-dir", default="training/strength")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--search-rollouts", type=int, default=0)
    parser.add_argument("--search-topk", type=int, default=6)
    parser.add_argument("--search-prior", type=float, default=0.15)
    parser.add_argument("--search-max-actions", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="how many concurrent predictions the model server merges into one forward pass",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    plan = parse_plan(args.plan)
    checkpoint = Path(args.checkpoint)
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    port = resolve_port(args.port, args.host)
    print(f"[suite] model server port={port}", flush=True)

    server_command = [
        sys.executable,
        "-m",
        "training.scripts.serve_model",
        "--checkpoint",
        str(checkpoint),
        "--host",
        args.host,
        "--port",
        str(port),
        "--device",
        args.device,
        "--batch-size",
        str(args.batch_size),
    ]
    print(f"[suite] starting model server: {' '.join(server_command)}", flush=True)
    server = subprocess.Popen(server_command, cwd=PROJECT_ROOT)
    try:
        wait_for_health(f"http://{args.host}:{port}/health")
        model_url = f"http://{args.host}:{port}/predict"
        results: list[Path] = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [
                pool.submit(
                    run_shard,
                    index,
                    games,
                    seed,
                    model_url=model_url,
                    tag=args.tag,
                    out_dir=out_dir,
                    target=args.target,
                    max_rounds=args.max_rounds,
                    search_rollouts=args.search_rollouts,
                    search_topk=args.search_topk,
                    search_prior=args.search_prior,
                    search_max_actions=args.search_max_actions,
                )
                for index, (games, seed) in enumerate(plan)
            ]
            for future in futures:
                results.append(future.result())

        print("\n=== pooled summary ===", flush=True)
        summary = subprocess.run(
            [
                sys.executable,
                "training/scripts/summarize_strength_runs.py",
                "--runs",
                *[str(path) for path in results],
            ],
            cwd=PROJECT_ROOT,
            check=False,
        )
        if summary.returncode != 0:
            raise SystemExit(f"summarize failed with exit {summary.returncode}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
