#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="${MODE:-full}"                       # smoke | full | max
SYMBOLIC_STAGE="${SYMBOLIC_STAGE:-deep}"   # deep | ultra
DATA_ROOT="${DATA_ROOT:-/kaggle/working/conceptarc_meta_router_data}"
ROUTER_ROOT="${ROUTER_ROOT:-/kaggle/working/meta_router_deep_v4}"
CORPUS_DIR="${CORPUS_DIR:-}"
MODEL_PATH="${MODEL_PATH:-}"
ADAPTER_PATH="${ADAPTER_PATH:-}"
LOAD_MODE="${LOAD_MODE:-auto}"            # auto | 4bit | bf16

if [[ "$LOAD_MODE" != "auto" && "$LOAD_MODE" != "4bit" && "$LOAD_MODE" != "bf16" ]]; then
  echo "ERROR: LOAD_MODE must be auto|4bit|bf16, got: $LOAD_MODE" >&2
  exit 2
fi

if [[ "$SYMBOLIC_STAGE" != "deep" && "$SYMBOLIC_STAGE" != "ultra" ]]; then
  echo "ERROR: SYMBOLIC_STAGE must be exactly 'deep' or 'ultra', got: $SYMBOLIC_STAGE" >&2
  exit 2
fi

DIAG=(python "$ROOT/diagnose_DEEP_V4.py")
if [[ -n "$CORPUS_DIR" ]]; then
  DIAG+=(--corpus_dir "$CORPUS_DIR")
fi

echo "[diagnose] ${DIAG[*]}"
"${DIAG[@]}"

python "$ROOT/test_DEEP_V4.py"

BUILD=(
  python "$ROOT/build_meta_router_training_data_DEEP_V4.py"
  --output_root "$DATA_ROOT"
  --symbolic_deep_stage "$SYMBOLIC_STAGE"
  --load_mode "$LOAD_MODE"
)
if [[ -n "$CORPUS_DIR" ]]; then BUILD+=(--corpus_dir "$CORPUS_DIR"); fi
if [[ -n "$MODEL_PATH" ]]; then BUILD+=(--model_path "$MODEL_PATH"); fi
if [[ -n "$ADAPTER_PATH" ]]; then BUILD+=(--adapter_path "$ADAPTER_PATH"); fi

case "$MODE" in
  smoke)
    BUILD+=(--max_instances 16 --skip_color --no_loo)
    ;;
  full)
    ;;
  max)
    BUILD+=(--symbolic_loo --include_symbolic_ultra)
    ;;
  *)
    echo "ERROR: MODE must be smoke|full|max, got: $MODE" >&2
    exit 2
    ;;
esac

echo "[run] ${BUILD[*]}"
"${BUILD[@]}"

RUN_DIR="$(find "$DATA_ROOT" -maxdepth 1 -type d -name 'run_*' | sort | tail -1)"
if [[ -z "$RUN_DIR" ]]; then
  echo "ERROR: no run_* directory found in $DATA_ROOT" >&2
  exit 3
fi

# A small smoke subset normally contains only early train rows after stable
# sorting, so smoke mode validates the builder but intentionally does not train.
if [[ "$MODE" == "smoke" ]]; then
  echo "SMOKE DATA BUILD COMPLETE: $RUN_DIR"
  exit 0
fi

python "$ROOT/train_meta_router_DEEP_V4.py" \
  --data_dir "$RUN_DIR" \
  --output_dir "$ROUTER_ROOT"

echo "DONE"
echo "Data   : $RUN_DIR"
echo "Router : $ROUTER_ROOT"
