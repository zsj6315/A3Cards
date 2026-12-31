"""Serve a trained checkpoint for the TypeScript strength benchmark.

Usage:
    python -m training.scripts.serve_model \
        --checkpoint training/runs/<run>/best.pt \
        --port 8776

The server exposes POST /predict with the observation payload produced by
training/bridge/observation.ts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.a3_ai.evaluate import _load_checkpoint
from training.a3_ai.model_server import ModelServer


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve an A3 checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[serve] CUDA is not available; using CPU.")
        args.device = "cpu"

    device = torch.device(args.device)
    model, checkpoint = _load_checkpoint(args.checkpoint, device)
    print(
        f"[serve] checkpoint={args.checkpoint} step={checkpoint.get('step')} "
        f"params={model.count_parameters():,} device={device}"
    )

    server = ModelServer(model, device=device, host=args.host, port=args.port)
    server.start()
    print("[serve] press Ctrl-C to stop")
    try:
        while True:
            import time

            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()

if __name__ == "__main__":
    main()
