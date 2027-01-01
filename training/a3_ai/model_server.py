"""Local HTTP model service used by the TypeScript strength benchmark.

Endpoint:
    POST /predict  {phase, global, cards, players, actions}
    -> {policy, value_team, value_score, action_count}

The server is intentionally local-only by default. The training dashboard and
the model server are separate ports.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch

from .features import collate
from .model import A3PolicyValueNet, masked_softmax
from .schema import (
    Action,
    ActionType,
    Observation,
    Phase,
)


_PHASE_BY_NAME = {
    "play": Phase.PLAY,
    "return": Phase.RETURN,
    "pick": Phase.PICK,
    "reveal": Phase.REVEAL,
}


def observation_from_payload(payload: dict[str, Any]) -> Observation:
    actions = tuple(
        Action(
            type=ActionType(int(action["type"])),
            card_ids=tuple(action["cards"]),
            feats=np.asarray(action["feats"], dtype=np.float32),
            legal=bool(action.get("legal", True)),
        )
        for action in payload["actions"]
    )
    return Observation(
        global_feats=np.asarray(payload["global"], dtype=np.float32),
        card_feats=np.asarray(payload["cards"], dtype=np.float32),
        player_feats=np.asarray(payload["players"], dtype=np.float32),
        actions=actions,
        phase=_PHASE_BY_NAME[str(payload["phase"])],
    )


class ModelServer:
    def __init__(
        self,
        model: A3PolicyValueNet,
        *,
        device: str | torch.device = "cpu",
        host: str = "127.0.0.1",
        port: int = 8766,
        action_chunk_size: int = 4096,
    ) -> None:
        self.model = model
        self.device = device
        self.host = host
        self.port = port
        self.action_chunk_size = action_chunk_size
        self._lock = threading.RLock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_model(self, model: A3PolicyValueNet) -> None:
        with self._lock:
            self.model = model

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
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
                policy = masked_softmax(
                    output.logits,
                    batch.action_mask,
                    temperature=1.0,
                )[0]
        return {
            "policy": [float(value) for value in policy.detach().cpu().tolist()],
            "value_team": float(output.value_team[0].detach().cpu().item()),
            "value_score": float(output.value_score[0].detach().cpu().item()),
            "action_count": int(batch.action_mask.sum().item()),
        }

    def start(self) -> None:
        if self._httpd is not None:
            return
        server = self

        class Handler(BaseHTTPRequestHandler):
            # Keep-alive: the TypeScript harness reuses one pooled connection for
            # many predictions, so HTTP/1.0's "close after every response" would
            # reset the socket between requests.
            protocol_version = "HTTP/1.1"
            timeout = 60

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 - stdlib API
                if self.path == "/health":
                    self._send(200, {"ok": True})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802 - stdlib API
                if self.path != "/predict":
                    self._send(404, {"error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    response = server.predict(payload)
                except Exception as error:  # noqa: BLE001 - return a readable benchmark error
                    self._send(400, {"error": f"{type(error).__name__}: {error}"})
                    return
                self._send(200, response)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="a3-model-server",
            daemon=True,
        )
        self._thread.start()
        print(f"[model-server] http://{self.host}:{self.port}/predict")

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd = None
        self._thread = None
