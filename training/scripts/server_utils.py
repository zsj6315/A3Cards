"""Shared helpers for the training/evaluation driver scripts.

The three drivers (``run_strength_suite.py``, ``compare_models.py``,
``gen_m2_data.py``) all need the same three things: a way to launch the
TypeScript bridge, a way to wait for the model service to become healthy, and a
model service process whose lifetime is tied to the driver. Keeping them in one
place is what makes the "always reap the server" guarantee possible: the
previous copies each had their own shutdown path, so a failed health check
leaked the server process (and its CUDA context) in one driver but not another.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.scripts.port_utils import resolve_port  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def search_defaults() -> dict[str, float]:
    """搜索超参的唯一事实来源（TypeScript 侧读的是同一个文件）。"""

    path = PROJECT_ROOT / "training" / "configs" / "search.defaults.json"
    return json.loads(path.read_text(encoding="utf-8"))


def tsx_prefix() -> list[str]:
    """Command prefix that runs a TypeScript bridge script with tsx."""

    npx = shutil.which("npx")
    if npx:
        return [npx, "tsx"]
    node = shutil.which("node")
    cli = PROJECT_ROOT / "node_modules" / "tsx" / "dist" / "cli.mjs"
    if node and cli.exists():
        return [node, str(cli)]
    raise SystemExit("neither npx nor node_modules/tsx was found")


def wait_for_health(url: str, timeout: float = 180.0) -> None:
    """Block until the model service answers ``/health``."""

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
    raise TimeoutError(f"model server did not become healthy: {last_error}")


def parse_plan(text: str) -> list[tuple[int, int]]:
    """Parse a ``<games>:<seed>`` plan.

    Duplicate seeds are rejected: every shard writes ``<tag>_seed<seed>.json``,
    so two shards with the same seed would write the same file concurrently and
    produce a truncated result file.
    """

    plan: list[tuple[int, int]] = []
    seen: set[int] = set()
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise SystemExit(f"bad plan entry {chunk!r}, expected <games>:<seed>")
        games_text, seed_text = chunk.split(":", 1)
        games = int(games_text)
        seed = int(seed_text)
        if games <= 0:
            raise SystemExit(f"bad plan entry {chunk!r}, games must be positive")
        if seed in seen:
            raise SystemExit(
                f"duplicate seed {seed} in --plan: every shard writes its own "
                "<tag>_seed<seed>.json file, so a repeated seed would be written "
                "by two shards at once"
            )
        seen.add(seed)
        plan.append((games, seed))
    if not plan:
        raise SystemExit("--plan must contain at least one <games>:<seed> entry")
    return plan


@contextmanager
def model_server(
    checkpoint: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    device: str = "cuda",
    batch_size: int = 8,
    keep_alive: bool = True,
    timeout: float = 180.0,
    attempts: int = 3,
) -> Iterator[tuple[str, int]]:
    """Run the model service for the duration of the block.

    Yields ``(predict_url, port)``. The server process is always terminated
    when the block exits, including when the health check fails. When the port
    is picked automatically, a failed health check is retried on a fresh port:
    the free-port probe cannot reserve the port, so another process may take
    it in between.
    """

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        requested = port if port > 0 else 0
        resolved = resolve_port(requested, host)
        command = [
            sys.executable,
            "-m",
            "training.scripts.serve_model",
            "--checkpoint",
            str(checkpoint),
            "--host",
            host,
            "--port",
            str(resolved),
            "--device",
            device,
            "--batch-size",
            str(batch_size),
        ]
        if not keep_alive:
            command.append("--no-keep-alive")
        print(f"[server] starting model server: {' '.join(command)}", flush=True)
        process = subprocess.Popen(command, cwd=PROJECT_ROOT)
        try:
            wait_for_health(f"http://{host}:{resolved}/health", timeout)
        except TimeoutError as error:
            last_error = error
            _terminate(process)
            if requested > 0 or attempt == attempts:
                raise SystemExit(str(error)) from error
            print(f"[server] health check failed ({error}); retrying on a new port", flush=True)
            continue
        try:
            yield f"http://{host}:{resolved}/predict", resolved
        finally:
            _terminate(process)
        return
    raise SystemExit(f"model server did not start: {last_error}")


def _terminate(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
