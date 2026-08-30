#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT="${SPLIT:-test}"
ROUTING_MODE="${ROUTING_MODE:-quality}"
LOAD_MODE="${LOAD_MODE:-bf16}"
NUM_GPUS="${NUM_GPUS:-4}"
CMD=(python "$ROOT/ARC_FINAL_V5_SAFE_L4x4.py" --split "$SPLIT" --routing_mode "$ROUTING_MODE" --load_mode "$LOAD_MODE" --num_gpus "$NUM_GPUS")
if [[ "$SPLIT" != "test" && "${SCORE:-0}" == "1" ]]; then CMD+=(--score); fi
echo "[V5] ${CMD[*]}"
"${CMD[@]}"
