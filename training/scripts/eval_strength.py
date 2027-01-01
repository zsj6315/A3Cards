"""Serve a checkpoint and run the paired strength comparison in one command.

Starts the model server (or the pass-bias diagnostic server), waits for
``/health``, runs ``compare_strength.py`` and always stops the server again.

Example:
    python training/scripts/eval_strength.py \
        --checkpoint training/runs/<run>/best.pt \
        --games 60 --seeds 11,22,33 --out training/strength/v2_ctrl.json
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from training.scripts.port_utils import resolve_port  # noqa: E402


def wait_for_health(url: str, timeout: float = 120.0) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--seeds", default="11,22,33")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--out")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pass-bias", type=float, default=None)
    parser.add_argument("--search-rollouts", type=int, default=0)
    parser.add_argument("--search-topk", type=int, default=6)
    parser.add_argument("--search-prior", type=float, default=0.15)
    parser.add_argument("--search-max-actions", type=int, default=24)
    args = parser.parse_args()

    port = resolve_port(args.port, args.host)

    if args.pass_bias is None:
        server_command = [
            sys.executable,
            "-m",
            "training.scripts.serve_model",
            "--checkpoint",
            args.checkpoint,
            "--host",
            args.host,
            "--port",
            str(port),
            "--device",
            args.device,
        ]
    else:
        server_command = [
            sys.executable,
            "training/scripts/diagnostics/serve_policy_variant.py",
            "--checkpoint",
            args.checkpoint,
            "--host",
            args.host,
            "--port",
            str(port),
            "--device",
            args.device,
            "--pass-bias",
            str(args.pass_bias),
        ]

    server = subprocess.Popen(server_command, cwd=PROJECT_ROOT)
    try:
        wait_for_health(f"http://{args.host}:{port}/health")
        compare = [
            sys.executable,
            "training/scripts/compare_strength.py",
            "--model-url",
            f"http://{args.host}:{port}/predict",
            "--games",
            str(args.games),
            "--target",
            str(args.target),
            "--max-rounds",
            str(args.max_rounds),
            "--seeds",
            args.seeds,
        ]
        if args.out:
            compare.extend(["--out", args.out])
        if args.search_rollouts > 0:
            compare.extend([
                "--search-rollouts", str(args.search_rollouts),
                "--search-topk", str(args.search_topk),
                "--search-prior", str(args.search_prior),
                "--search-max-actions", str(args.search_max_actions),
            ])
        result = subprocess.run(compare, cwd=PROJECT_ROOT, check=False)
        if result.returncode != 0:
            raise SystemExit(f"compare_strength failed with exit {result.returncode}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
