"""Diagnostic model server: serve a checkpoint with a modified policy rule.

This is a *new* diagnostic file; the production server
(``training/a3_ai/model_server.py``) is untouched. It exists to test
inference-side hypotheses (for example "the model loses because it fails to
pass") without retraining anything.

Supported variants:
    --pass-bias DELTA   add DELTA to the PASS action logit (play phase only)
    --temperature T     softmax temperature (default 1.0, same as production)

Usage:
    python training/scripts/diagnostics/serve_policy_variant.py \
        --checkpoint training/runs/a3-ai-first-20261231-193111/best.pt \
        --port 8778 --pass-bias 0.5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from training.a3_ai.evaluate import _load_checkpoint  # noqa: E402
from training.a3_ai.features import collate  # noqa: E402
from training.a3_ai.model import masked_softmax  # noqa: E402
from training.a3_ai.model_server import ModelServer, observation_from_payload  # noqa: E402
from training.a3_ai.schema import ActionType  # noqa: E402


class VariantModelServer(ModelServer):
    def __init__(self, model, *, pass_bias: float = 0.0, temperature: float = 1.0, **kwargs):
        super().__init__(model, **kwargs)
        self.pass_bias = pass_bias
        self.temperature = temperature

    def predict(self, payload: dict) -> dict:
        observation = observation_from_payload(payload)
        batch = collate([observation], device=self.device)
        with self._lock:
            self.model.eval()
            with torch.no_grad():
                output = self.model.forward_chunked(
                    batch.global_feats,
                    batch.card_feats,
                    batch.player_feats,
                    batch.action_type,
                    batch.action_card_mask,
                    batch.action_feats,
                    batch.phase,
                    action_chunk_size=self.action_chunk_size,
                )
                logits = output.logits.clone()
                if self.pass_bias and observation.phase.name == "PLAY":
                    pass_type = int(ActionType.PASS)
                    is_pass = batch.action_type[0] == pass_type
                    if bool(is_pass.any()):
                        logits[0, is_pass] += self.pass_bias
                policy = masked_softmax(
                    logits,
                    batch.action_mask,
                    temperature=self.temperature,
                )[0]
        return {
            "policy": [float(value) for value in policy.detach().cpu().tolist()],
            "value_team": float(output.value_team[0].detach().cpu().item()),
            "value_score": float(output.value_score[0].detach().cpu().item()),
            "action_count": int(batch.action_mask.sum().item()),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8778)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pass-bias", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, checkpoint = _load_checkpoint(Path(args.checkpoint), device)
    print(
        f"[variant] checkpoint={args.checkpoint} step={checkpoint.get('step')} "
        f"pass_bias={args.pass_bias} temperature={args.temperature} device={device}"
    )
    server = VariantModelServer(
        model,
        pass_bias=args.pass_bias,
        temperature=args.temperature,
        device=device,
        host=args.host,
        port=args.port,
    )
    server.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
