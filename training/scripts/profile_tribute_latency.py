"""Break down where the tribute-phase latency actually goes.

The largest observed legal-action set has six figures of actions. This script
separates JSON transport cost from model inference cost so the optimisation
target is unambiguous.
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

from training.a3_ai.evaluate import _load_checkpoint
from training.a3_ai.features import collate
from training.a3_ai.model import masked_softmax
from training.a3_ai.model_server import observation_from_payload


def biggest_sample(path: str) -> dict:
    biggest = None
    biggest_count = -1
    with Path(path).open("r", encoding="utf-8") as handle:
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
    parser = argparse.ArgumentParser(description="Profile tribute-phase latency")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8777/predict")
    parser.add_argument("--data", default="training/data/selfplay.jsonl")
    args = parser.parse_args()

    payload = biggest_sample(args.data)
    actions = payload["actions"]
    encoded = json.dumps(payload).encode("utf-8")
    print(f"largest sample: phase={payload['phase']} actions={len(actions)}")
    print(f"request json size = {len(encoded) / (1024 * 1024):.2f} MiB")

    start = time.perf_counter()
    json.loads(encoded)
    print(f"client json.loads      = {(time.perf_counter() - start) * 1000:.1f} ms")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = _load_checkpoint(args.checkpoint, device)
    model.eval()

    start = time.perf_counter()
    observation = observation_from_payload(payload)
    parse_ms = (time.perf_counter() - start) * 1000

    with torch.no_grad():
        start = time.perf_counter()
        batch = collate([observation], device=device)
        build_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        output = model.forward_chunked(
            batch.global_feats,
            batch.card_feats,
            batch.player_feats,
            batch.action_type,
            batch.action_card_mask,
            batch.action_feats,
            batch.phase,
            action_chunk_size=4096,
        )
        policy = masked_softmax(output.logits, batch.action_mask)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        response_payload = {
            "policy": [float(value) for value in policy.detach().cpu().tolist()],
            "value_team": float(output.value_team[0].detach().cpu().item()),
            "value_score": float(output.value_score[0].detach().cpu().item()),
            "action_count": int(batch.action_mask.sum().item()),
        }
        response_bytes = json.dumps(response_payload, ensure_ascii=False).encode("utf-8")
        respond_ms = (time.perf_counter() - start) * 1000

    print(f"observation parse      = {parse_ms:.1f} ms")
    print(f"collate (featurise)    = {build_ms:.1f} ms")
    print(f"model forward chunked  = {infer_ms:.1f} ms")
    print(
        f"response json encode   = {respond_ms:.1f} ms "
        f"({len(response_bytes) / (1024 * 1024):.2f} MiB)"
    )

    request = urllib.request.Request(
        args.url,
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.loads(response.read().decode("utf-8"))
    http_ms = (time.perf_counter() - start) * 1000

    print(f"full http round trip   = {http_ms:.1f} ms")
    print(f"  -> transport overhead = {http_ms - infer_ms - build_ms:.1f} ms")
    print(f"action_count={body['action_count']} policy_len={len(body['policy'])}")


if __name__ == "__main__":
    main()
