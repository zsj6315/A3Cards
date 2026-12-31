#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "== versions =="
node -v
npm -v
python3 --version

echo "== python deps =="
python3 - <<'PY'
import torch
import numpy
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("numpy", numpy.__version__)
PY

echo "== memory =="
free -h || true
cat /sys/fs/cgroup/memory.max 2>/dev/null || true
cat /sys/fs/cgroup/memory.current 2>/dev/null || true
cat /sys/fs/cgroup/memory.events 2>/dev/null || true
ulimit -a || true

echo "== ports =="
ss -ltnp 2>/dev/null | grep -E ':(8765|8766)\b' || echo "ports 8765/8766 free"

echo "== data =="
ls -lh training/data/selfplay.jsonl 2>/dev/null || echo "no selfplay.jsonl yet"

echo "== disk =="
df -h .
