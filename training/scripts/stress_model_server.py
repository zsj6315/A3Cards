"""Stress the model server with the largest legal-action set in the data.

The tribute phase can produce six-figure legal-action counts. This script
replays the biggest self-play observation through the HTTP model server and
reports latency and peak GPU memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.selfplay_data import load_selfplay_jsonl


def biggest_sample(path: str) -> dict:
    biggest = None
    biggest_count = -1
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            count = len(payload["actions"])
            if count > biggest_count:
                biggest_count = count
                biggest = payload
    if biggest is None:
        raise SystemExit("no samples found")
    return biggest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress the model server")
    parser.add_argument("--url", default="http://127.0.0.1:8777/predict")
    parser.add_argument("--data", default="training/data/selfplay.jsonl")
    args = parser.parse_args()

    payload = biggest_sample(args.data)
    actions = payload["actions"]
    print(f"largest sample: phase={payload['phase']} actions={len(actions)}")

    request = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed = (time.perf_counter() - start) * 1000

    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"http_200 latency_ms={elapsed:.1f} action_count={body['action_count']}")
    print(f"policy_len={len(body['policy'])} peak_gpu_mb(server-side n/a) {peak_mb:.1f}")
    print(f"value_team={body['value_team']:.4f} value_score={body['value_score']:.4f}")


if __name__ == "__main__":
    main()
