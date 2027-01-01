"""Compare two models head to head on paired games.

Both models sit at the same table (A and B take two seats, the remaining two
seats play the heuristic). The verdict is the paired bootstrap CI of the win
rate difference; the model is declared stronger only when the lower bound is
above zero.

When checkpoints are given, two model servers are started for the run; otherwise
the supplied URLs are used as-is.

Example:
    python training/scripts/compare_models.py \
        --checkpoint-a training/runs/a3-ai-v4-search-20270101-111009/best.pt \
        --checkpoint-b training/runs/a3-ai-m2-.../best.pt \
        --plan 120:11,120:22,120:33,120:44,120:55 \
        --out training/strength/m2_vs_m1.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.strength_stats import (  # noqa: E402
    paired_bootstrap_ci,
    paired_rank_summary,
    sign_test,
)
from training.scripts.port_utils import resolve_port  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_KIND = "a3-duel-run"
RESULT_VERSION = 1


def tsx_prefix() -> list[str]:
    npx = shutil.which("npx")
    if npx:
        return [npx, "tsx"]
    node = shutil.which("node")
    cli = PROJECT_ROOT / "node_modules" / "tsx" / "dist" / "cli.mjs"
    if node and cli.exists():
        return [node, str(cli)]
    raise SystemExit("neither npx nor node_modules/tsx was found")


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


def start_server(checkpoint: str, port: int, device: str) -> subprocess.Popen:
    command = [
        sys.executable,
        "-m",
        "training.scripts.serve_model",
        "--checkpoint",
        checkpoint,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        device,
    ]
    print(f"[duel] starting server: {' '.join(command)}", flush=True)
    process = subprocess.Popen(command, cwd=PROJECT_ROOT)
    wait_for_health(f"http://127.0.0.1:{port}/health")
    return process


def run_duel(
    games: int,
    seed: int,
    *,
    url_a: str,
    url_b: str,
    target: int,
    max_rounds: int,
    search_a: int,
    search_b: int,
) -> dict:
    command = [
        *tsx_prefix(),
        "training/bridge/duel.ts",
        "--model-a-url",
        url_a,
        "--model-b-url",
        url_b,
        "--games",
        str(games),
        "--target",
        str(target),
        "--max-rounds",
        str(max_rounds),
        "--seed",
        str(seed),
    ]
    if search_a > 0:
        command.extend(["--search-a-rollouts", str(search_a)])
    if search_b > 0:
        command.extend(["--search-b-rollouts", str(search_b)])
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"duel failed with exit {result.returncode}\n{result.stderr[-4000:]}"
        )
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise SystemExit(f"duel produced no JSON result\n{result.stdout[-2000:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-a")
    parser.add_argument("--checkpoint-b")
    parser.add_argument("--model-a-url", default="http://127.0.0.1:8777/predict")
    parser.add_argument("--model-b-url", default="http://127.0.0.1:8778/predict")
    parser.add_argument("--plan", default="120:11,120:22,120:33,120:44,120:55")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--search-a-rollouts", type=int, default=0)
    parser.add_argument("--search-b-rollouts", type=int, default=0)
    parser.add_argument("--port-a", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--port-b", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out")
    args = parser.parse_args()

    plan = parse_plan(args.plan)

    servers: list[subprocess.Popen] = []
    url_a = args.model_a_url
    url_b = args.model_b_url
    port_a = resolve_port(args.port_a)
    port_b = resolve_port(args.port_b)
    if port_b == port_a:
        port_b = resolve_port(0)
    try:
        if args.checkpoint_a:
            servers.append(start_server(args.checkpoint_a, port_a, args.device))
            url_a = f"http://127.0.0.1:{port_a}/predict"
        if args.checkpoint_b:
            servers.append(start_server(args.checkpoint_b, port_b, args.device))
            url_b = f"http://127.0.0.1:{port_b}/predict"

        ranks_a: list[int] = []
        ranks_b: list[int] = []
        score_diffs: list[float] = []
        for games, seed in plan:
            print(f"[duel] games={games} seed={seed}", flush=True)
            payload = run_duel(
                games,
                seed,
                url_a=url_a,
                url_b=url_b,
                target=args.target,
                max_rounds=args.max_rounds,
                search_a=args.search_a_rollouts,
                search_b=args.search_b_rollouts,
            )
            ranks_a.extend(int(rank) for rank in payload["ranks_a"])
            ranks_b.extend(int(rank) for rank in payload["ranks_b"])
            score_diffs.extend(float(value) for value in payload["score_diffs"])

        total = len(ranks_a)
        wins_a = sum(1 for rank in ranks_a if rank == 1)
        wins_b = sum(1 for rank in ranks_b if rank == 1)

        print("\n=== duel summary ===")
        print(
            f"A games={total} wins={wins_a} win_rate={wins_a / total:.3f} "
            f"top2_rate={sum(1 for r in ranks_a if r <= 2) / total:.3f} "
            f"avg_rank={sum(ranks_a) / total:.3f}"
        )
        print(
            f"B games={total} wins={wins_b} win_rate={wins_b / total:.3f} "
            f"top2_rate={sum(1 for r in ranks_b if r <= 2) / total:.3f} "
            f"avg_rank={sum(ranks_b) / total:.3f}"
        )

        outcome = paired_rank_summary(ranks_a, ranks_b)
        better, worse, tie = outcome["better"], outcome["worse"], outcome["tie"]
        n, k, p_value = sign_test(better, worse)
        print("\n=== paired ranks (lower is better) ===")
        print(f"A better {better} / tie {tie} / B better {worse}")
        print(f"sign test: n={n} k={k} two-sided p={p_value:.4f}")

        low, high = paired_bootstrap_ci(ranks_a, ranks_b)
        delta = (wins_a - wins_b) / total
        print(f"\nwin_rate delta (A - B) = {delta:+.4f}")
        print(f"paired bootstrap 95% CI: [{low:+.4f}, {high:+.4f}]")
        print(
            "avg score delta (A - B) = "
            f"{sum(score_diffs) / total:+.3f}"
        )

        if high < 0:
            verdict = "A is WEAKER than B (CI excludes 0)"
        elif low > 0:
            verdict = "A is STRONGER than B (CI excludes 0)"
        else:
            verdict = "no significant difference (CI includes 0)"
        print(f"\nverdict: {verdict}")

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({
                "kind": RESULT_KIND,
                "version": RESULT_VERSION,
                "plan": plan,
                "target": args.target,
                "max_rounds": args.max_rounds,
                "model_a_url": url_a,
                "model_b_url": url_b,
                "search_a_rollouts": args.search_a_rollouts,
                "search_b_rollouts": args.search_b_rollouts,
                "ranks_a": ranks_a,
                "ranks_b": ranks_b,
                "score_diffs": score_diffs,
            }, indent=2) + "\n", encoding="utf-8")
            print(f"[duel] wrote {out_path}")
    finally:
        for server in servers:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
