"""Tiny dependency-free training dashboard.

Run a local HTTP server; the training loop updates a shared state object. The
page polls /metrics.json and renders the latest training/benchmark metrics.
"""

from __future__ import annotations

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class DashboardState:
    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = initial or {}

    def update(self, **values: Any) -> None:
        with self._lock:
            self._data.update(values)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)


class MetricsDashboard:
    def __init__(
        self,
        state: DashboardState,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        refresh_seconds: int = 5,
    ) -> None:
        self.state = state
        self.host = host
        self.port = port
        self.refresh_seconds = max(1, refresh_seconds)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._httpd is not None:
            return

        state = self.state
        refresh = self.refresh_seconds

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 - stdlib API
                if self.path in {"/", "/index.html"}:
                    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A3 AI Training</title>
<style>
body {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
       margin: 24px; background: #111; color: #e8e8e8; }}
h1 {{ font-size: 18px; }}
table {{ border-collapse: collapse; margin: 12px 0 24px; }}
th, td {{ border: 1px solid #333; padding: 6px 10px; text-align: left; }}
th {{ background: #1d1d1d; }}
pre {{ background: #181818; padding: 12px; overflow: auto; max-height: 60vh; }}
.subtle {{ color: #888; }}
</style>
</head>
<body>
<h1>A3 AI Training</h1>
<p class="subtle">auto refresh: {refresh}s · endpoint: <code>/metrics.json</code></p>
<h2>Summary</h2>
<table id="summary"><tbody><tr><td>loading…</td></tr></tbody></table>
<h2>Raw metrics</h2>
<pre id="raw">loading…</pre>
<script>
const refreshMs = {refresh * 1000};
function row(k, v) {{
  return `<tr><th>${{k}}</th><td>${{v === null || v === undefined ? '' : JSON.stringify(v)}}</td></tr>`;
}}
function renderSummary(data) {{
  const offline = (data.offline && data.offline.overall) || {{}};
  const strength = data.strength || {{}};
  const rows = [
    row('run', data.run_name),
    row('status', data.status),
    row('step', data.step),
    row('max_steps', data.max_steps),
    row('lr', data.lr),
    row('best_score', data.best_score),
    row('verify_metric', data.verify_metric),
    row('policy_top1', offline.policy_top1),
    row('policy_nll', offline.policy_nll),
    row('value_mae', offline.value_mae),
    row('round_reward_mae', offline.round_reward_mae),
    row('step_reward_mae', offline.step_reward_mae),
    row('rank_acc', offline.rank_acc),
    row('identity_acc', offline.identity_acc),
    row('strength_win_rate', strength.win_rate),
    row('strength_avg_rank', strength.avg_rank),
    row('strength_avg_score_diff', strength.avg_score_diff),
    row('strength_games', strength.games),
    row('last_verify_at', data.last_verify_at),
  ];
  document.getElementById('summary').querySelector('tbody').innerHTML = rows.join('');
}}
async function refresh() {{
  try {{
    const response = await fetch('/metrics.json', {{cache: 'no-store'}});
    const data = await response.json();
    renderSummary(data);
    document.getElementById('raw').textContent = JSON.stringify(data, null, 2);
  }} catch (error) {{
    document.getElementById('raw').textContent = String(error);
  }}
}}
refresh();
setInterval(refresh, refreshMs);
</script>
</body>
</html>"""
                    self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if self.path == "/metrics.json":
                    body = json.dumps(
                        state.snapshot(),
                        ensure_ascii=False,
                        indent=2,
                    ).encode("utf-8")
                    self._send(200, body, "application/json; charset=utf-8")
                    return
                if self.path == "/health":
                    body = b'{"ok":true}'
                    self._send(200, body, "application/json")
                    return
                self._send(404, b'{"error":"not found"}', "application/json")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="a3-dashboard",
            daemon=True,
        )
        self._thread.start()
        shown_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        print(f"[dashboard] http://{shown_host}:{self.port}/")

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd = None
        self._thread = None
