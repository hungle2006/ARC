#!/usr/bin/env bash
set -euo pipefail

WHEELHOUSE="${WHEELHOUSE:-}"
REQ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/requirements_meta_router.txt"

python - <<'PY'
mods=["numpy","pandas","sklearn","joblib","torch","transformers","peft","bitsandbytes"]
for m in mods:
    try:
        x=__import__(m)
        print(f"[OK] {m}: {getattr(x,'__version__','installed')}")
    except Exception as e:
        print(f"[MISSING] {m}: {e}")
PY

if [[ -n "$WHEELHOUSE" ]]; then
  python -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
  echo "No WHEELHOUSE supplied. No internet install attempted."
  echo "On Kaggle, the required packages are usually already present."
fi
