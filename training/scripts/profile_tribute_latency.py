"""Break down where the tribute-phase latency actually goes.

The largest observed legal-action set has six figures of actions. This script
separates JSON transport cost from model inference cost so the optimisation
target is unambiguous.

Every action in the self-play data carries a "feats" key, so counting them in
the raw line gives the exact action count without parsing every sample; the
winner is then verified against the parsed payload and the raw line is reused
for the HTTP request instead of being re-serialised.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.evaluate import _load_checkpoint
from training.a3_ai.features import collate
from training.a3_ai.model import masked_softmax
from training.a3_ai.model_server import observation_from_payload

ACTION_MARKER = '"feats"'


def biggest_sample(path: str) -> tuple[str, dict]:
    """Return the raw line and payload of the sample with the most actions."""

    best_raw = ""
    best_payload: dict = {}
    best_count = -1

    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            count = line.count(ACTION_MARKER)
            if count <= best_count:
                continue
            payload = json.loads(line)
            actions = len(payload["actions"])
            if actions > best_count:
                best_count = actions
                best_raw = line
                best_payload = payload

    if not best_payload:
        raise SystemExit("no samples found")

    # The marker count must agree with the real action count, otherwise fall
    # back to a full scan.
    if best_raw.count(ACTION_MARKER) != len(best_payload["actions"]):
        return _biggest_sample_by_scan(path)

    return best_raw, best_payload


def _biggest_sample_by_scan(path: str) -> tuple[str, dict]:
    best_raw = ""
    best_payload: dict = {}
    best_count = -1

    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            actions = len(payload["actions"])
            if actions > best_count:
                best_count = actions
                best_raw = line
                best_payload = payload

    return best_raw, best_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile tribute-phase latency")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8777/predict")
    parser.add_argument("--data", default="training/data/selfplay.jsonl")
    args = parser.parse_args()

    raw_line, payload = biggest_sample(args.data)
    encoded = raw_line.encode("utf-8")
    actions = payload["actions"]
    print(f"largest sample: phase={payload['phase']} actions={len(actions)}")
    print(f"request json size = {len(encoded) / (1024 * 1024):.2f} MiB")

    start = time.perf_counter()
    json.loads(encoded)
    parse_client_ms = (time.perf_counter() - start) * 1000
    print(f"client json.loads      = {parse_client_ms:.1f} ms")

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

    # The HTTP round trip already contains the server-side parse, collate,
    # forward and response encode, so only the socket time is left over.
    server_ms = parse_ms + build_ms + infer_ms + respond_ms
    print(f"full http round trip   = {http_ms:.1f} ms")
    print(f"  -> server-side work  = {server_ms:.1f} ms")
    print(f"  -> transport overhead = {http_ms - server_ms:.1f} ms")
    print(f"action_count={body['action_count']} policy_len={len(body['policy'])}")


if __name__ == "__main__":
    main()
