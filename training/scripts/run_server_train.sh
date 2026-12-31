#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-training/configs/train.server.json}"
PYTHON="${PYTHON:-python3}"
MATCHES="${MATCHES:-20}"
TARGET="${TARGET:-5}"
MAX_ROUNDS="${MAX_ROUNDS:-8}"
MAX_SAMPLES="${MAX_SAMPLES:-5000}"
REGENERATE_DATA="${REGENERATE_DATA:-1}"

# CPU training on small cloud VMs: reduce thread arenas to avoid OOM.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

echo "[server-train] root=$ROOT"
echo "[server-train] config=$CONFIG"

if [[ "$REGENERATE_DATA" == "1" || ! -f training/data/selfplay.jsonl ]]; then
  echo "[server-train] generating self-play data"
  npm run selfplay -- \
    --matches "$MATCHES" \
    --target "$TARGET" \
    --max-rounds "$MAX_ROUNDS" \
    --max-samples "$MAX_SAMPLES" \
    --out training/data/selfplay.jsonl
fi

echo "[server-train] starting training"
exec "$PYTHON" -m training.a3_ai.train --config "$CONFIG"
