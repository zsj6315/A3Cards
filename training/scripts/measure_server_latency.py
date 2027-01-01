"""Measure the HTTP round-trip latency of the model service."""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.schema import CARD_IDS  # noqa: E402


def make_payload(action_count: int) -> dict:
    return {
        "phase": "play",
        "global": [0.0] * 48,
        "cards": [[0.0] * 32 for _ in CARD_IDS],
        "players": [[0.0] * 24 for _ in range(4)],
        "actions": [
            {"type": 0, "cards": [], "feats": [0.0] * 25, "legal": True}
            for _ in range(action_count)
        ],
    }


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8777/predict"
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    for action_count in (4, 32, 512):
        body = json.dumps(make_payload(action_count)).encode("utf-8")
        durations: list[float] = []
        server_totals: list[float] = []
        server_predicts: list[float] = []
        server_forwards: list[float] = []
        server_queues: list[float] = []
        server_handoffs: list[float] = []
        for index in range(iterations + 3):
            start = time.perf_counter()
            request = urllib.request.Request(
                url,
                data=body,
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read())
            elapsed = (time.perf_counter() - start) * 1000
            if index >= 3:
                durations.append(elapsed)
                timing = payload.get("timing_ms") or {}
                if timing:
                    server_totals.append(float(timing.get("total", 0.0)))
                    server_predicts.append(float(timing.get("predict", 0.0)))
                    server_forwards.append(float(timing.get("forward", 0.0)))
                    server_queues.append(float(timing.get("queue", 0.0)))
                    server_handoffs.append(float(timing.get("handoff", 0.0)))
        print(
            f"actions={action_count:5d} bytes={len(body):8d} "
            f"p50={statistics.median(durations):7.2f}ms "
            f"p95={sorted(durations)[int(0.95 * len(durations)) - 1]:7.2f}ms "
            f"server_total={statistics.median(server_totals) if server_totals else 0:7.2f} "
            f"predict={statistics.median(server_predicts) if server_predicts else 0:7.2f} "
            f"forward={statistics.median(server_forwards) if server_forwards else 0:7.2f} "
            f"queue={statistics.median(server_queues) if server_queues else 0:7.2f} "
            f"handoff={statistics.median(server_handoffs) if server_handoffs else 0:7.2f}"
        )


if __name__ == "__main__":
    main()
