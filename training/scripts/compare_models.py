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
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.strength_stats import (  # noqa: E402
    print_paired_report,
    report_paired,
)
from training.scripts.server_utils import (  # noqa: E402
    model_server,
    parse_plan,
    search_defaults,
    tsx_prefix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_KIND = "a3-duel-run"
RESULT_VERSION = 1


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
    search_a_topk: int,
    search_b_topk: int,
    search_a_prior: float,
    search_b_prior: float,
    search_a_max_actions: int,
    search_b_max_actions: int,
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
        command.extend([
            "--search-a-rollouts", str(search_a),
            "--search-a-topk", str(search_a_topk),
            "--search-a-prior", str(search_a_prior),
            "--search-a-max-actions", str(search_a_max_actions),
        ])
    if search_b > 0:
        command.extend([
            "--search-b-rollouts", str(search_b),
            "--search-b-topk", str(search_b_topk),
            "--search-b-prior", str(search_b_prior),
            "--search-b-max-actions", str(search_b_max_actions),
        ])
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
    defaults = search_defaults()
    parser.add_argument("--checkpoint-a")
    parser.add_argument("--checkpoint-b")
    parser.add_argument("--model-a-url", default="http://127.0.0.1:8777/predict")
    parser.add_argument("--model-b-url", default="http://127.0.0.1:8778/predict")
    parser.add_argument("--plan", default="120:11,120:22,120:33,120:44,120:55")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--search-a-rollouts", type=int, default=0)
    parser.add_argument("--search-b-rollouts", type=int, default=0)
    parser.add_argument("--search-a-topk", type=int, default=defaults["topK"])
    parser.add_argument("--search-b-topk", type=int, default=defaults["topK"])
    parser.add_argument("--search-a-prior", type=float, default=defaults["priorWeight"])
    parser.add_argument("--search-b-prior", type=float, default=defaults["priorWeight"])
    parser.add_argument(
        "--search-a-max-actions", type=int, default=defaults["maxActions"]
    )
    parser.add_argument(
        "--search-b-max-actions", type=int, default=defaults["maxActions"]
    )
    parser.add_argument("--port-a", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--port-b", type=int, default=0, help="0 picks a free port")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="并行对局进程数（共享同一对模型服务）",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out")
    args = parser.parse_args()

    plan = parse_plan(args.plan)

    url_a = args.model_a_url
    url_b = args.model_b_url
    with ExitStack() as stack:
        if args.checkpoint_a:
            predict_a, _ = stack.enter_context(
                model_server(
                    args.checkpoint_a,
                    host="127.0.0.1",
                    port=args.port_a,
                    device=args.device,
                )
            )
            url_a = predict_a
        if args.checkpoint_b:
            predict_b, _ = stack.enter_context(
                model_server(
                    args.checkpoint_b,
                    host="127.0.0.1",
                    port=args.port_b,
                    device=args.device,
                )
            )
            url_b = predict_b

        ranks_a: list[int] = []
        ranks_b: list[int] = []
        score_diffs: list[float] = []

        def run_entry(entry: tuple[int, int]) -> dict:
            games, seed = entry
            print(f"[duel] games={games} seed={seed}", flush=True)
            return run_duel(
                games,
                seed,
                url_a=url_a,
                url_b=url_b,
                target=args.target,
                max_rounds=args.max_rounds,
                search_a=args.search_a_rollouts,
                search_b=args.search_b_rollouts,
                search_a_topk=args.search_a_topk,
                search_b_topk=args.search_b_topk,
                search_a_prior=args.search_a_prior,
                search_b_prior=args.search_b_prior,
                search_a_max_actions=args.search_a_max_actions,
                search_b_max_actions=args.search_b_max_actions,
            )

        if args.workers > 1:
            # 所有 worker 共享同一对模型服务（服务内部合批），只多开 node 对局进程。
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                payloads = list(pool.map(run_entry, plan))
        else:
            payloads = [run_entry(entry) for entry in plan]

        for payload in payloads:
            ranks_a.extend(int(rank) for rank in payload["ranks_a"])
            ranks_b.extend(int(rank) for rank in payload["ranks_b"])
            score_diffs.extend(float(value) for value in payload["score_diffs"])

        total = len(ranks_a)
        report = report_paired(ranks_a, ranks_b)

        print("\n=== duel summary ===")
        print(
            f"A games={total} wins={report['wins_model']} "
            f"win_rate={report['win_rate_model']:.3f} "
            f"top2_rate={report['top2_rate_model']:.3f} "
            f"avg_rank={report['avg_rank_model']:.3f}"
        )
        print(
            f"B games={total} wins={report['wins_baseline']} "
            f"win_rate={report['win_rate_baseline']:.3f} "
            f"top2_rate={report['top2_rate_baseline']:.3f} "
            f"avg_rank={report['avg_rank_baseline']:.3f}"
        )

        print_paired_report(report, "A", "B")
        print(
            "avg score delta (A - B) = "
            f"{sum(score_diffs) / total:+.3f}"
        )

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
                "verdict": report["verdict"],
                "ci_low": report["ci_low"],
                "ci_high": report["ci_high"],
            }, indent=2) + "\n", encoding="utf-8")
            print(f"[duel] wrote {out_path}")


if __name__ == "__main__":
    main()
