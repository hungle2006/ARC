#!/usr/bin/env python3
# Compatibility entrypoint: V4 final inference is superseded by V5 SAFE.
from ARC_FINAL_V5_SAFE_L4x4 import main

if __name__ == "__main__":
    print("[compat] arc_final_adaptive_pipeline_V4.py -> ARC_FINAL_V5_SAFE_L4x4.py", flush=True)
    main()
