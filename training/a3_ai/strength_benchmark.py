"""Run the TypeScript model-vs-heuristic strength benchmark."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

from .config import PROJECT_ROOT


def _tsx_prefix() -> list[str]:
    npx = shutil.which("npx")
    if npx:
        return [npx, "tsx"]
    node = shutil.which("node")
    cli = PROJECT_ROOT / "node_modules" / "tsx" / "dist" / "cli.mjs"
    if node and cli.exists():
        return [node, str(cli)]
    raise FileNotFoundError("neither npx nor node_modules/tsx was found")


def run_strength_benchmark(
    *,
    model_url: str,
    games: int,
    target: int,
    max_rounds: int,
    timeout_sec: int,
    seed: int,
) -> dict[str, Any]:
    try:
        command = [
            *_tsx_prefix(),
            "training/bridge/benchmark.ts",
            "--model-url", model_url,
            "--games", str(games),
            "--target", str(target),
            "--max-rounds", str(max_rounds),
            "--seed", str(seed),
        ]
    except FileNotFoundError as error:
        return {"error": str(error), "games": 0}
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"strength benchmark timed out after {timeout_sec}s", "games": 0}

    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if result.returncode != 0:
        return {
            "error": f"strength benchmark exit {result.returncode}",
            "stderr": stderr[-2000:],
            "stdout": stdout[-2000:],
            "games": 0,
        }

    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "win_rate" in payload:
            return payload
    return {
        "error": "strength benchmark produced no JSON result",
        "stdout": stdout[-2000:],
        "stderr": stderr[-2000:],
        "games": 0,
    }
