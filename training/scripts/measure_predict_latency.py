"""Time the in-process model predict path (no HTTP)."""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.evaluate import _load_checkpoint  # noqa: E402
from training.a3_ai.model_server import ModelServer  # noqa: E402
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
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else (
        "training/runs/a3-ai-v4-search-20270101-111009/best.pt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = _load_checkpoint(checkpoint, device)
    server = ModelServer(model, device=device)
    # The predict path only answers once the batcher thread runs, so the worker
    # has to be started; without it every request would wait forever.
    server.start_batch_worker()

    import threading

    def bench(label: str) -> None:
        for action_count in (4, 32, 512):
            payload = make_payload(action_count)
            durations: list[float] = []
            for index in range(40):
                start = time.perf_counter()
                server.predict(payload)
                elapsed = (time.perf_counter() - start) * 1000
                if index >= 5:
                    durations.append(elapsed)
            print(
                f"{label} actions={action_count:5d} "
                f"in-process p50={statistics.median(durations):7.2f}ms "
                f"p95={sorted(durations)[int(0.95 * len(durations)) - 1]:7.2f}ms"
            )

    try:
        bench("main-thread ")
        thread = threading.Thread(target=bench, args=("worker-thread",))
        thread.start()
        thread.join()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
