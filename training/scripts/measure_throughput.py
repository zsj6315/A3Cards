"""Measure the aggregate throughput of the model service with N concurrent clients."""

from __future__ import annotations

import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.schema import CARD_IDS  # noqa: E402


def make_body(action_count: int) -> bytes:
    return json.dumps({
        "phase": "play",
        "global": [0.0] * 48,
        "cards": [[0.0] * 32 for _ in CARD_IDS],
        "players": [[0.0] * 24 for _ in range(4)],
        "actions": [
            {"type": 0, "cards": [], "feats": [0.0] * 25, "legal": True}
            for _ in range(action_count)
        ],
    }).encode("utf-8")


def worker(url: str, body: bytes, count: int, out: list[float]) -> None:
    # One persistent connection per client: the TypeScript harness reuses a
    # pooled keep-alive connection, so opening a new socket per request would
    # measure connection setup instead of the model service.
    parts = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(
        parts.hostname or "127.0.0.1",
        parts.port or 80,
        timeout=60,
    )
    headers = {
        "content-type": "application/json",
        "content-length": str(len(body)),
    }
    path = parts.path or "/predict"
    durations: list[float] = []
    try:
        for _ in range(count):
            start = time.perf_counter()
            connection.request("POST", path, body=body, headers=headers)
            response = connection.getresponse()
            response.read()
            if response.status != 200:
                raise RuntimeError(f"predict failed with status {response.status}")
            durations.append((time.perf_counter() - start) * 1000)
    finally:
        connection.close()
    out.extend(durations)


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8793/predict"
    clients = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    per_client = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    action_count = int(sys.argv[4]) if len(sys.argv) > 4 else 4

    body = make_body(action_count)
    results: list[list[float]] = [[] for _ in range(clients)]
    threads = [
        threading.Thread(target=worker, args=(url, body, per_client, results[index]))
        for index in range(clients)
    ]
    start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - start

    total = clients * per_client
    latencies = [value for chunk in results for value in chunk]
    print(
        f"clients={clients} requests={total} elapsed={elapsed:.2f}s "
        f"throughput={total / elapsed:.1f} req/s "
        f"p50={statistics.median(latencies):.1f}ms "
        f"p95={sorted(latencies)[int(0.95 * len(latencies)) - 1]:.1f}ms"
    )


if __name__ == "__main__":
    main()
