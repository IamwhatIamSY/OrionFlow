#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GRAPH="${GRAPH:-$ROOT/input/demo.el}"
BATCH="${BATCH:-1000}"
ROUNDS="${ROUNDS:-2}"
GPU_BUDGET_MB="${GPU_BUDGET_MB:-64}"
UPDATE_ARENA_MB="${UPDATE_ARENA_MB:-512}"

make -C "$ROOT/storage" clean
make -C "$ROOT/orionflow" clean
make -C "$ROOT/storage" verify_strict_updates
make -C "$ROOT/orionflow" bfs-async.o
make -C "$ROOT" bfs-async

"$ROOT/storage/verify_strict_updates"

ORION_VERIFY_CORRECTNESS=1 \
ORION_GPU_BUDGET_MB="$GPU_BUDGET_MB" \
ORION_UPDATE_ARENA_MB="$UPDATE_ARENA_MB" \
ORION_MIGRATE_HIGH=100 \
ORION_MIGRATE_LOW=0 \
"$ROOT/bfs-async" \
  --input "$GRAPH" --source 1 --direct true \
  --batch "$BATCH" --round "$ROUNDS"
