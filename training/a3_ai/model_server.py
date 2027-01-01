"""Local HTTP model service used by the TypeScript strength benchmark.

Endpoint:
    POST /predict  {phase, global, cards, players, actions}
    -> {policy, value_team, value_score, action_count}

The server is intentionally local-only by default. The training dashboard and
the model server are separate ports.
"""

from __future__ import annotations

import json
import queue
import threading
import time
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


class _PendingRequest:
    """One queued prediction request."""

    __slots__ = ("observation", "event", "result", "error", "picked_at", "forwarded_at")

    def __init__(self, observation: Observation) -> None:
        self.observation = observation
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: Exception | None = None
        self.picked_at = 0.0
        self.forwarded_at = 0.0


class ModelServer:
    def __init__(
        self,
        model: A3PolicyValueNet,
        *,
        device: str | torch.device = "cpu",
        host: str = "127.0.0.1",
        port: int = 8766,
        action_chunk_size: int = 4096,
        batch_size: int = 8,
        batch_wait_ms: float = 2.0,
        keep_alive: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.host = host
        self.port = port
        self.action_chunk_size = action_chunk_size
        self.batch_size = max(1, batch_size)
        self.batch_wait = max(0.0, batch_wait_ms / 1000.0)
        self.keep_alive = keep_alive
        self._lock = threading.RLock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[_PendingRequest | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._keep_alive_thread: threading.Thread | None = None
        self.batches = 0
        self.requests = 0

    def set_model(self, model: A3PolicyValueNet) -> None:
        with self._lock:
            self.model = model

    # ------------------------------------------------------------------ #
    # Batched inference                                                   #
    # ------------------------------------------------------------------ #

    def _forward_rows(self, observations: list[Observation]) -> list[dict[str, Any]]:
        """Run one forward pass for a list of same-phase observations."""

        started = time.perf_counter()
        batch = collate(observations, device=self.device)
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
                policies = masked_softmax(
                    output.logits,
                    batch.action_mask,
                    temperature=1.0,
                )
        forward_ms = (time.perf_counter() - started) * 1000
        policy_rows = policies.detach().cpu().tolist()
        value_team = output.value_team.detach().cpu().tolist()
        value_score = output.value_score.detach().cpu().tolist()
        counts = batch.action_mask.sum(dim=-1).detach().cpu().tolist()
        results: list[dict[str, Any]] = []
        for row, observation in enumerate(observations):
            count = len(observation.actions)
            results.append({
                "policy": [float(value) for value in policy_rows[row][:count]],
                "value_team": float(value_team[row]),
                "value_score": float(value_score[row]),
                "action_count": int(counts[row]),
                "forward_ms": forward_ms,
            })
        return results

    def _process_batch(self, pending: list[_PendingRequest]) -> None:
        for request in pending:
            request.picked_at = time.perf_counter()
        by_phase: dict[Phase, list[_PendingRequest]] = {}
        for request in pending:
            by_phase.setdefault(request.observation.phase, []).append(request)
        for group in by_phase.values():
            try:
                results = self._forward_rows([item.observation for item in group])
            except Exception as error:  # noqa: BLE001 - report to every waiter
                for item in group:
                    item.error = error
                    item.event.set()
                continue
            for item, result in zip(group, results):
                item.result = result
                item.forwarded_at = time.perf_counter()
                item.event.set()

    def _worker_loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                self._queue.task_done()
                break
            batch = [first]
            deadline = time.perf_counter() + self.batch_wait
            while len(batch) < self.batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    extra = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if extra is None:
                    self._queue.task_done()
                    break
                batch.append(extra)
            self.batches += 1
            self.requests += len(batch)
            self._process_batch(batch)
            for _ in batch:
                self._queue.task_done()

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Predict one observation, batching concurrent requests together.

        The model is small enough that a single request is dominated by CUDA
        launch latency (~30 ms), not by arithmetic. Batching the requests that
        arrive while a batch is in flight amortises that latency and is what
        makes multi-shard strength runs finish in minutes instead of hours.
        """

        observation = observation_from_payload(payload)
        request = _PendingRequest(observation)
        started = time.perf_counter()
        self._queue.put(request)
        request.event.wait()
        finished = time.perf_counter()
        if request.error is not None:
            raise request.error
        assert request.result is not None
        request.result["queue_ms"] = (request.picked_at - started) * 1000
        request.result["handoff_ms"] = (finished - request.forwarded_at) * 1000
        return request.result

    def _keep_alive_loop(self) -> None:
        """Keep the GPU clocks boosted between requests.

        A consumer GPU that idles between requests drops to its lowest power
        state, and a single small forward pass then costs ~35 ms instead of
        ~5 ms. A tiny matmul every few milliseconds keeps the clocks up, which
        matters a lot when the harness only has one or two clients.
        """

        if self.device.type != "cuda":
            return
        try:
            import torch as _torch

            matrix = _torch.eye(64, device=self.device)
            while True:
                with _torch.no_grad():
                    matrix = matrix @ matrix.T
                    matrix = matrix / matrix.norm()
                time.sleep(0.005)
        except Exception:  # noqa: BLE001 - the keep-alive is best effort
            return

    def start(self) -> None:
        if self._httpd is not None:
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="a3-model-batcher",
            daemon=True,
        )
        self._worker.start()
        if self.keep_alive:
            self._keep_alive_thread = threading.Thread(
                target=self._keep_alive_loop,
                name="a3-gpu-keep-alive",
                daemon=True,
            )
            self._keep_alive_thread.start()
        server = self

        class Handler(BaseHTTPRequestHandler):
            # Keep-alive: the TypeScript harness reuses one pooled connection for
            # many predictions, so HTTP/1.0's "close after every response" would
            # reset the socket between requests.
            protocol_version = "HTTP/1.1"
            timeout = 60
            # The headers and the body go out as two separate writes; with
            # Nagle enabled the second write waits for the peer's delayed ACK,
            # which adds ~40 ms to every prediction. TCP_NODELAY removes it.
            disable_nagle_algorithm = True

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
                started = time.perf_counter()
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    parsed = time.perf_counter()
                    response = server.predict(payload)
                    predicted = time.perf_counter()
                    forward_ms = float(response.get("forward_ms", 0.0))
                    queue_ms = float(response.get("queue_ms", 0.0))
                    handoff_ms = float(response.get("handoff_ms", 0.0))
                    response.pop("forward_ms", None)
                    response.pop("queue_ms", None)
                    response.pop("handoff_ms", None)
                    response["timing_ms"] = {
                        "parse": (parsed - started) * 1000,
                        "predict": (predicted - parsed) * 1000,
                        "forward": forward_ms,
                        "queue": queue_ms,
                        "handoff": handoff_ms,
                        "total": (predicted - started) * 1000,
                    }
                except Exception as error:  # noqa: BLE001 - return a readable benchmark error
                    self._send(400, {"error": f"{type(error).__name__}: {error}"})
                    return
                self._send(200, response)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self._httpd.request_queue_size = 128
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
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=5)
            self._worker = None
