"""Check that batched inference returns the same policy as single-request inference."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.schema import CARD_IDS  # noqa: E402


def make_body(action_count: int) -> bytes:
    return json.dumps({
        "phase": "play",
        "global": [0.1] * 48,
        "cards": [[float(i % 7) for i in range(32)] for _ in CARD_IDS],
        "players": [[0.2] * 24 for _ in range(4)],
        "actions": [
            {
                "type": index % 6,
                "cards": [],
                "feats": [float((index + step) % 5) for step in range(25)],
                "legal": True,
            }
            for index in range(action_count)
        ],
    }).encode("utf-8")


def fetch(url: str, body: bytes) -> list[float]:
    request = urllib.request.Request(
        url, data=body, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())["policy"]


def main() -> None:
    url_a = sys.argv[1]
    url_b = sys.argv[2]
    worst = 0.0
    for action_count in (1, 3, 17, 128, 512):
        body = make_body(action_count)
        first = fetch(url_a, body)
        second = fetch(url_b, body)
        if len(first) != len(second):
            raise SystemExit(f"length mismatch for {action_count}")
        delta = max(abs(a - b) for a, b in zip(first, second))
        worst = max(worst, delta)
        print(f"actions={action_count:4d} max_abs_diff={delta:.3e}")
    print(f"worst={worst:.3e} -> {'OK' if worst < 1e-4 else 'MISMATCH'}")


if __name__ == "__main__":
    main()
