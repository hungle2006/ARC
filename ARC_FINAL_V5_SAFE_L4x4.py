#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ARC_FINAL_V5_SAFE_L4x4.py
=================================

Final adaptive ARC-AGI inference pipeline for Kaggle — V5 SAFE.

V5 safety fixes:
  - NEVER seeds hidden-test output from public sample_submission.json.
  - Forces runtime hidden TEST split during Kaggle competition reruns.
  - Deletes stale submission.json before inference and writes final output atomically.
  - Fingerprints runtime challenge content so public/evaluation shards cannot be reused on hidden test.
  - Strict submission validation: exact task IDs, exact test-counts, only attempt_1/attempt_2,
    rectangular 1..30 grids, Python int colors 0..9.
  - Robust Qwen grid parser accepts compact rows, spaced rows, bracket/JSON grids.
  - Detects generation truncation and retries with a larger token budget.
  - Strong output-shape evidence prevents symbolic hypotheses from dominating with impossible shapes.
  - Conservative symbolic ranking; QLoRA/D4 consensus and cross-family agreement receive priority.
  - Resume-safe 4xL4 sharding and deterministic merge.

Designed for:
  - 4 x NVIDIA L4 (independent task-sharded workers via torchrun)
  - Qwen3-4B-Thinking-2507 + frozen PEFT/QLoRA adapter
  - ARC_DEEP V4.4 engine + V5 safety layer symbolic program-synthesis engine
  - Meta-Router V4 trained from ConceptARC
  - adaptive FAST -> QLoRA cheap -> DEEP -> D4 -> Color
  - optional ULTRA if a usable symbolic_ultra_gain router exists
  - top-2 candidate ranking
  - resume-safe JSONL shards
  - automatic merge to submission.json
  - optional scoring on training/evaluation splits when solutions are available

The script intentionally imports the feature builders and QLoRA inference class
from build_meta_router_training_data_DEEP_V4.py.  This keeps inference-time
feature names/semantics aligned with those used to train Meta-Router.

Typical Kaggle use
------------------
Test/submission:
    python arc_final_adaptive_pipeline_V4.py --split test

Public evaluation benchmark:
    python arc_final_adaptive_pipeline_V4.py --split evaluation --score

High-quality mode is the default:
    --routing_mode quality

Faster routing:
    --routing_mode speed

Exhaustive ablation:
    --routing_mode exhaustive

Important:
  * Place this file in the same ARC_DEEP folder as:
      build_meta_router_training_data_DEEP_V4.py
      arc_program_synthesis_DEEP_COMPLETE.py
      meta_router_runtime_DEEP_V4.py
      adaptive_routing_policy_DEEP_V4.py
    OR pass --arc_deep_dir explicitly.
  * /kaggle/input is read-only. Outputs go to /kaggle/working.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# =============================================================================
# ENVIRONMENT
# =============================================================================

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


# =============================================================================
# SMALL IO
# =============================================================================

Grid = List[List[int]]


def env_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def env_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def env_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_parent_process() -> bool:
    return "LOCAL_RANK" not in os.environ


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any, indent: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    tmp.replace(path)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A last partial line can exist if a notebook was interrupted.
                continue
    return rows


def grid_key(grid: Optional[Grid]) -> Optional[Tuple[Tuple[int, ...], ...]]:
    if grid is None:
        return None
    return tuple(tuple(int(x) for x in row) for row in grid)


def exact_grid(a: Optional[Grid], b: Optional[Grid]) -> bool:
    return a is not None and b is not None and grid_key(a) == grid_key(b)


def valid_grid(g: Any) -> bool:
    if not isinstance(g, list) or not (1 <= len(g) <= 30):
        return False
    if not g or not all(isinstance(r, list) and r for r in g):
        return False
    w = len(g[0])
    if not (1 <= w <= 30) or any(len(r) != w for r in g):
        return False
    for r in g:
        for x in r:
            if isinstance(x, bool) or not isinstance(x, int) or not (0 <= x <= 9):
                return False
    return True


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def stable_hash(obj: Any, n: int = 12) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]


PIPELINE_VERSION = "5.0-safe"


def env_truthy(name: str) -> bool:
    v = str(os.environ.get(name, "")).strip().lower()
    return v not in {"", "0", "false", "no", "none", "null"}


def canonical_grid(g: Any) -> Optional[Grid]:
    """Convert a valid grid to pure Python ints; reject bool/numpy/object junk."""
    if not isinstance(g, list) or not (1 <= len(g) <= 30):
        return None
    if not all(isinstance(r, list) and r for r in g):
        return None
    w = len(g[0])
    if not (1 <= w <= 30) or any(len(r) != w for r in g):
        return None
    out: Grid = []
    for r in g:
        rr = []
        for x in r:
            if isinstance(x, bool):
                return None
            try:
                xi = int(x)
            except Exception:
                return None
            # Do not silently coerce non-integral floats.
            try:
                if float(x) != float(xi):
                    return None
            except Exception:
                pass
            if not (0 <= xi <= 9):
                return None
            rr.append(xi)
        out.append(rr)
    return out


def challenge_content_fingerprint(challenges: Dict[str, Any], n: int = 16) -> str:
    """Fingerprint actual runtime tasks, not only their path."""
    payload = json.dumps(
        challenges,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:n]


def parse_task_ids_csv(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    ids = [x.strip() for x in value.split(",") if x.strip()]
    return ids or None


def select_challenges(challenges: Dict[str, Any], task_ids_csv: Optional[str]) -> Dict[str, Any]:
    ids = parse_task_ids_csv(task_ids_csv)
    if not ids:
        return challenges
    missing = [x for x in ids if x not in challenges]
    if missing:
        raise KeyError(f"Unknown --task_ids: {missing[:20]}")
    return {x: challenges[x] for x in ids}


# =============================================================================
# PATH DISCOVERY
# =============================================================================

REQUIRED_ARC_DEEP_FILES = [
    "build_meta_router_training_data_DEEP_V4.py",
    "arc_program_synthesis_DEEP_COMPLETE.py",
    "meta_router_runtime_DEEP_V4.py",
    "adaptive_routing_policy_DEEP_V4.py",
]


def looks_like_arc_deep(path: Path) -> bool:
    return path.is_dir() and all((path / x).exists() for x in REQUIRED_ARC_DEEP_FILES)


def discover_arc_deep(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not looks_like_arc_deep(p):
            raise FileNotFoundError(f"Invalid --arc_deep_dir: {p}")
        return p

    here = Path(__file__).resolve().parent
    if looks_like_arc_deep(here):
        return here

    preferred = [
        Path("/kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP"),
        Path("/kaggle/input/arc-qlora/ARC_DEEP"),
        Path("/kaggle/working/ARC_DEEP"),
    ]
    for p in preferred:
        if looks_like_arc_deep(p):
            return p

    roots = [Path("/kaggle/input"), Path("/kaggle/working")]
    for root in roots:
        if not root.exists():
            continue
        for f in root.rglob("build_meta_router_training_data_DEEP_V4.py"):
            p = f.parent
            if looks_like_arc_deep(p):
                return p

    raise FileNotFoundError(
        "Could not locate ARC_DEEP. Pass --arc_deep_dir explicitly."
    )


def looks_like_router_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(path.glob("*/router.joblib"))


def discover_router_root(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not looks_like_router_root(p):
            raise FileNotFoundError(
                f"Invalid --router_root (no */router.joblib found): {p}"
            )
        return p

    preferred = [
        Path("/kaggle/input/datasets/leminhhung0101/routermodel/meta_router_deep_v4"),
        Path("/kaggle/input/routermodel/meta_router_deep_v4"),
        Path("/kaggle/working/meta_router_deep_v4"),
    ]
    for p in preferred:
        if looks_like_router_root(p):
            return p

    for root in [Path("/kaggle/input"), Path("/kaggle/working")]:
        if not root.exists():
            continue
        for p in root.rglob("meta_router_deep_v4"):
            if looks_like_router_root(p):
                return p

    raise FileNotFoundError(
        "Could not find meta_router_deep_v4 with router.joblib files. "
        "Pass --router_root."
    )


def find_named_file(name: str, explicit: Optional[str] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    preferred_roots = [
        Path("/kaggle/input/competitions/arc-prize-2026"),
        Path("/kaggle/input/arc-prize-2026"),
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
    ]
    for root in preferred_roots:
        p = root / name
        if p.exists():
            return p

    for root in [Path("/kaggle/input"), Path("/kaggle/working")]:
        if not root.exists():
            continue
        hits = list(root.rglob(name))
        if hits:
            # Prefer competition paths and shallow paths.
            hits.sort(
                key=lambda p: (
                    "competition" not in str(p).lower(),
                    len(p.parts),
                    str(p),
                )
            )
            return hits[0]

    raise FileNotFoundError(
        f"Could not find {name}. Pass an explicit path."
    )


def optional_named_file(name: str) -> Optional[Path]:
    try:
        return find_named_file(name)
    except FileNotFoundError:
        return None


# =============================================================================
# IMPORT ARC_DEEP MODULES
# =============================================================================

def import_arc_modules(arc_deep_dir: Path):
    p = str(arc_deep_dir)
    if p not in sys.path:
        sys.path.insert(0, p)

    builder = importlib.import_module("build_meta_router_training_data_DEEP_V4")
    runtime_mod = importlib.import_module("meta_router_runtime_DEEP_V4")
    policy_mod = importlib.import_module("adaptive_routing_policy_DEEP_V4")
    return builder, runtime_mod, policy_mod


# =============================================================================
# COMPETITION DATA
# =============================================================================

SPLIT_FILES = {
    "training": (
        "arc-agi_training_challenges.json",
        "arc-agi_training_solutions.json",
    ),
    "evaluation": (
        "arc-agi_evaluation_challenges.json",
        "arc-agi_evaluation_solutions.json",
    ),
    "test": (
        "arc-agi_test_challenges.json",
        None,
    ),
}


def resolve_competition_paths(args) -> Tuple[Path, Optional[Path], Optional[Path]]:
    # Kaggle code-competition rerun replaces the test challenge content at
    # runtime.  Never allow an evaluation flag/path to survive that rerun.
    if env_truthy("KAGGLE_IS_COMPETITION_RERUN"):
        if args.split != "test":
            print(
                f"[rerun] forcing --split test (requested {args.split!r})",
                flush=True,
            )
        args.split = "test"
        args.score = False
        args.challenge_path = None
        args.solution_path = None
        args.task_ids = None

    challenge_name, solution_name = SPLIT_FILES[args.split]
    challenge = find_named_file(challenge_name, args.challenge_path)

    solution = None
    if args.solution_path:
        solution = Path(args.solution_path)
    elif solution_name:
        solution = optional_named_file(solution_name)

    # V5 deliberately ignores sample_submission.json. On code-competition
    # reruns the public sample can contain public/evaluation IDs while the
    # runtime test file contains hidden IDs. Seeding from that file can leave
    # extra task IDs and trigger Kaggle "incorrect format".
    sample = None
    return challenge, solution, sample

def task_query_count(task: Dict[str, Any]) -> int:
    return len(task.get("test", []))


# =============================================================================
# FEATURES ALIGNED WITH META-ROUTER TRAINING
# =============================================================================

def add_symbolic_legacy_aliases(features: Dict[str, float]) -> None:
    """
    The V4 training collector kept backward-compatible symbolic_* aliases
    pointing to FAST evidence.  Recreate them exactly.
    """
    mapping = {
        "symbolic_available": "symbolic_fast_available",
        "symbolic_best_train_fit": "symbolic_fast_best_train_fit",
        "symbolic_exact_rules": "symbolic_fast_exact_programs",
        "symbolic_unique_outputs": "symbolic_fast_unique_outputs",
        "symbolic_output_top_share": "symbolic_fast_output_top_share",
        "symbolic_hypothesis_entropy": "symbolic_fast_hypothesis_entropy",
        "symbolic_best_complexity": "symbolic_fast_best_complexity",
        "symbolic_second_complexity": "symbolic_fast_second_complexity",
        "symbolic_complexity_margin": "symbolic_fast_complexity_margin",
        "symbolic_runtime_s": "symbolic_fast_runtime_s",
    }
    for dst, src in mapping.items():
        features[dst] = safe_float(features.get(src, 0.0))


def build_pre_router_features(
    B,
    demos: List[Dict[str, Any]],
    query: Grid,
    fast_result: Dict[str, Any],
    cheap_views: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, float], Optional[Grid], Optional[Grid], Dict[str, float]]:
    features: Dict[str, float] = {}
    features.update(B.static_task_features(demos, query))
    features.update(B.advanced_symbolic_features(fast_result, "symbolic_fast"))
    add_symbolic_legacy_aliases(features)

    fast_pred = fast_result.get("candidate")

    cheap_pred, cheap_feats = B.consensus_summary(cheap_views, "qlora_cheap")
    features.update(cheap_feats)

    original_view = next((v for v in cheap_views if int(v.get("op", -1)) == 0), None)
    original_pred = (
        original_view.get("grid")
        if original_view and original_view.get("valid")
        else None
    )

    features["qlora_original_valid"] = float(original_pred is not None)
    features["qlora_original_logprob"] = safe_float(
        original_view.get("mean_logprob", 0.0) if original_view else 0.0
    )
    features["qlora_original_runtime_s"] = safe_float(
        original_view.get("runtime_s", 0.0) if original_view else 0.0
    )
    features["qlora_original_prompt_tokens"] = safe_float(
        original_view.get("prompt_tokens", 0.0) if original_view else 0.0
    )
    features["qlora_original_generated_tokens"] = safe_float(
        original_view.get("generated_tokens", 0.0) if original_view else 0.0
    )

    features["cross_symbolic_cheap_agree"] = float(
        fast_pred is not None
        and cheap_pred is not None
        and exact_grid(fast_pred, cheap_pred)
    )
    features["cross_symbolic_fast_cheap_agree"] = features[
        "cross_symbolic_cheap_agree"
    ]
    features["cross_original_cheap_agree"] = float(
        original_pred is not None
        and cheap_pred is not None
        and exact_grid(original_pred, cheap_pred)
    )

    return features, fast_pred, cheap_pred, cheap_feats


def add_deep_features(
    B,
    features: Dict[str, float],
    fast_pred: Optional[Grid],
    deep_result: Dict[str, Any],
) -> Optional[Grid]:
    features.update(B.advanced_symbolic_features(deep_result, "symbolic_deep"))
    deep_pred = deep_result.get("candidate")
    features["cross_symbolic_fast_deep_agree"] = float(
        fast_pred is not None
        and deep_pred is not None
        and exact_grid(fast_pred, deep_pred)
    )
    return deep_pred


def add_ultra_features(
    B,
    features: Dict[str, float],
    deep_pred: Optional[Grid],
    ultra_result: Dict[str, Any],
) -> Optional[Grid]:
    features.update(B.advanced_symbolic_features(ultra_result, "symbolic_ultra"))
    ultra_pred = ultra_result.get("candidate")
    features["cross_symbolic_deep_ultra_agree"] = float(
        deep_pred is not None
        and ultra_pred is not None
        and exact_grid(deep_pred, ultra_pred)
    )
    return ultra_pred


def add_d4_features(
    B,
    features: Dict[str, float],
    all_d4_views: Sequence[Dict[str, Any]],
    fast_pred: Optional[Grid],
    deep_pred: Optional[Grid],
) -> Tuple[Optional[Grid], Dict[str, float]]:
    d4_pred, d4_feats = B.consensus_summary(all_d4_views, "qlora_d4")
    features.update(d4_feats)

    features["cross_symbolic_d4_agree"] = float(
        fast_pred is not None
        and d4_pred is not None
        and exact_grid(fast_pred, d4_pred)
    )
    features["cross_symbolic_deep_d4_agree"] = float(
        deep_pred is not None
        and d4_pred is not None
        and exact_grid(deep_pred, d4_pred)
    )
    return d4_pred, d4_feats


def add_color_features(
    B,
    features: Dict[str, float],
    color_views: Sequence[Dict[str, Any]],
    fast_pred: Optional[Grid],
    deep_pred: Optional[Grid],
    d4_pred: Optional[Grid],
) -> Tuple[Optional[Grid], Dict[str, float]]:
    color_pred, color_feats = B.consensus_summary(color_views, "qlora_color")
    features.update(color_feats)

    features["cross_d4_color_agree"] = float(
        d4_pred is not None
        and color_pred is not None
        and exact_grid(d4_pred, color_pred)
    )
    features["cross_symbolic_color_agree"] = float(
        fast_pred is not None
        and color_pred is not None
        and exact_grid(fast_pred, color_pred)
    )
    features["cross_symbolic_deep_color_agree"] = float(
        deep_pred is not None
        and color_pred is not None
        and exact_grid(deep_pred, color_pred)
    )
    return color_pred, color_feats


# =============================================================================
# CANDIDATE RANKER
# =============================================================================

def infer_expected_shapes(
    demos: List[Dict[str, Any]],
    query: Grid,
) -> Dict[Tuple[int, int], float]:
    """Infer plausible output shapes with calibrated confidence.

    Confidence is intentionally strongest for relations supported by every
    demonstration and dependent on each input shape. Constant output shape is
    treated more cautiously when all demonstration inputs happen to share one
    shape.
    """
    qh, qw = len(query), len(query[0])
    shapes: Dict[Tuple[int, int], float] = {}
    if not demos:
        return shapes

    ins = [(len(p["input"]), len(p["input"][0])) for p in demos]
    outs = [(len(p["output"]), len(p["output"][0])) for p in demos]

    def add(shape, confidence):
        h, w = int(shape[0]), int(shape[1])
        if 1 <= h <= 30 and 1 <= w <= 30:
            shapes[(h, w)] = max(shapes.get((h, w), 0.0), float(confidence))

    # Strongest: every demonstration preserves HxW.
    if all(i == o for i, o in zip(ins, outs)):
        add((qh, qw), 1.00)

    # Constant additive relation across varied examples.
    deltas = [(oh - ih, ow - iw) for (ih, iw), (oh, ow) in zip(ins, outs)]
    if len(set(deltas)) == 1:
        dh, dw = deltas[0]
        add((qh + dh, qw + dw), 0.96)

    # Constant integer scale relation.
    scales = []
    scale_ok = True
    for (ih, iw), (oh, ow) in zip(ins, outs):
        if ih <= 0 or iw <= 0 or oh % ih != 0 or ow % iw != 0:
            scale_ok = False
            break
        scales.append((oh // ih, ow // iw))
    if scale_ok and scales and len(set(scales)) == 1:
        sh, sw = scales[0]
        add((qh * sh, qw * sw), 0.92)

    # Constant output shape: strong only if demonstration input shapes vary.
    if len(set(outs)) == 1:
        add(outs[0], 0.93 if len(set(ins)) > 1 else 0.76)

    return shapes


def strongest_shape_confidence(shapes: Dict[Tuple[int, int], float]) -> float:
    return max(shapes.values(), default=0.0)


def grid_shape(g: Optional[Grid]) -> Optional[Tuple[int, int]]:
    if g is None or not valid_grid(g):
        return None
    return (len(g), len(g[0]))


class CandidatePool:
    """Shape-aware, source-diverse top-2 candidate portfolio."""

    def __init__(self, demos: List[Dict[str, Any]], query: Grid):
        self.rows: Dict[Tuple[Tuple[int, ...], ...], Dict[str, Any]] = {}
        self.demos = demos
        self.query = query
        self.expected_shapes = infer_expected_shapes(demos, query)
        self.shape_confidence = strongest_shape_confidence(self.expected_shapes)

        all_seen = set()
        demo_out = set()
        for p in demos:
            for row in p["input"]:
                all_seen.update(int(x) for x in row)
            for row in p["output"]:
                all_seen.update(int(x) for x in row)
                demo_out.update(int(x) for x in row)
        for row in query:
            all_seen.update(int(x) for x in row)
        self.all_seen_colors = all_seen
        self.demo_output_colors = demo_out

    def add(
        self,
        grid: Optional[Grid],
        source: str,
        family: str,
        weight: float,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        g = canonical_grid(grid)
        if g is None:
            return
        k = grid_key(g)
        if k is None:
            return
        row = self.rows.setdefault(
            k,
            {
                "grid": g,
                "raw_score": 0.0,
                "sources": [],
                "families": set(),
                "details": [],
            },
        )
        row["raw_score"] += float(weight)
        row["sources"].append(str(source))
        row["families"].add(str(family))
        if detail is not None:
            row["details"].append(detail)

    def add_symbolic_result(
        self,
        result: Optional[Dict[str, Any]],
        stage: str,
        winner_weight: float,
        alt_weight: float,
        enabled: bool = True,
    ) -> None:
        if not enabled or not result:
            return
        candidate = result.get("candidate")
        agreement = safe_float(result.get("candidate_agreement", 0.0))
        n_exact = safe_float(result.get("num_exact_programs", 0.0))
        best_cost = result.get("best_cost")

        # Symbolic exact-train fit can overfit. Do NOT let it dominate merely
        # because it found one low-cost program. Require agreement/replication.
        trust = 0.35 + 0.65 * max(0.0, min(1.0, agreement))
        if n_exact <= 1:
            trust *= 0.72
        elif n_exact >= 2:
            trust *= 1.05
        complexity_bonus = (
            1.0 / (1.0 + 0.06 * float(best_cost))
            if best_cost is not None
            else 0.75
        )
        w = winner_weight * trust * complexity_bonus
        self.add(
            candidate,
            source=f"symbolic_{stage}_winner",
            family="symbolic",
            weight=w,
            detail={
                "agreement": agreement,
                "num_exact": n_exact,
                "best_cost": best_cost,
                "symbolic_trust": trust,
            },
        )

        # Alternate symbolic hypotheses are useful for attempt_2 but receive
        # deliberately small weight.
        for c in (result.get("candidate_programs") or [])[:80]:
            g = c.get("grid")
            cost = safe_float(c.get("cost", 10.0), 10.0)
            score = safe_float(c.get("score", 0.0), 0.0)
            aw = alt_weight * math.exp(-0.18 * max(cost, 0.0))
            aw *= 1.0 + 0.04 * max(score, 0.0)
            self.add(
                g,
                source=f"symbolic_{stage}_program",
                family="symbolic",
                weight=aw,
                detail={"program": c.get("program"), "cost": cost, "score": score},
            )

    def add_views(
        self,
        views: Sequence[Dict[str, Any]],
        family: str,
        base_weight: float,
    ) -> None:
        valid = [v for v in views if v.get("valid") and valid_grid(v.get("grid"))]
        if not valid:
            return
        counts = Counter(grid_key(v["grid"]) for v in valid)
        for v in valid:
            k = grid_key(v["grid"])
            support = counts[k] / max(len(valid), 1)
            lp = safe_float(v.get("mean_logprob", 0.0))
            lp_factor = 1.0 if lp == 0.0 else max(0.78, min(1.22, math.exp(lp / 8.0)))
            identity_bonus = 1.08 if int(v.get("op", -1)) == 0 else 1.0
            parse_bonus = 0.90 if v.get("parse_suspect") else 1.0
            w = base_weight * (0.72 + 0.62 * support) * lp_factor * identity_bonus * parse_bonus
            self.add(
                v.get("grid"),
                source=str(v.get("name", family)),
                family=family,
                weight=w,
                detail={
                    "support": support,
                    "mean_logprob": lp,
                    "runtime_s": safe_float(v.get("runtime_s", 0.0)),
                    "hit_token_limit": bool(v.get("hit_token_limit", False)),
                    "retried": bool(v.get("retried", False)),
                },
            )

    def add_consensus(
        self,
        grid: Optional[Grid],
        family: str,
        source: str,
        top_share: float,
        weight: float,
    ) -> None:
        self.add(
            grid,
            source=source,
            family=family,
            weight=weight * (0.65 + 0.95 * max(0.0, min(1.0, top_share))),
            detail={"top_share": top_share},
        )

    def _shape_adjustment(self, grid: Grid) -> float:
        if not self.expected_shapes:
            return 0.0
        shape = (len(grid), len(grid[0]))
        conf = self.expected_shapes.get(shape)
        max_conf = self.shape_confidence
        if conf is not None:
            return 2.6 * conf
        if max_conf >= 0.90:
            # This is intentionally much stronger than V4's -0.25. It prevents
            # a train-fitting symbolic crop from beating a shape-consistent
            # QLoRA/D4 candidate on same-shape ARC tasks.
            return -4.8 * max_conf
        return -0.70 * max_conf

    def _plausibility_adjustment(self, grid: Grid) -> float:
        adj = self._shape_adjustment(grid)
        colors = {int(x) for row in grid for x in row}
        unseen = colors - self.all_seen_colors
        if unseen:
            adj -= 0.30 * len(unseen)
        if colors & self.demo_output_colors:
            adj += 0.10
        return adj

    def ranked(self) -> List[Dict[str, Any]]:
        out = []
        for row in self.rows.values():
            fam_count = len(row["families"])
            cross_bonus = 1.35 * max(0, fam_count - 1)
            repetition_bonus = 0.10 * max(0, len(row["sources"]) - fam_count)
            final = (
                float(row["raw_score"])
                + cross_bonus
                + repetition_bonus
                + self._plausibility_adjustment(row["grid"])
            )
            z = dict(row)
            z["families"] = sorted(row["families"])
            z["shape"] = [len(row["grid"]), len(row["grid"][0])]
            z["shape_expected"] = bool(tuple(z["shape"]) in self.expected_shapes)
            z["final_score"] = float(final)
            out.append(z)

        out.sort(
            key=lambda r: (
                r["final_score"],
                r["shape_expected"],
                len(r["families"]),
                len(r["sources"]),
            ),
            reverse=True,
        )
        return out

    def top2(self) -> Tuple[Grid, Grid, List[Dict[str, Any]]]:
        ranked = self.ranked()
        if not ranked:
            g = canonical_grid(copy.deepcopy(self.query)) or [[0]]
            return g, copy.deepcopy(g), []

        # On high-confidence shape relations, prefer matching candidates for
        # attempt_1 whenever at least one exists.
        if self.shape_confidence >= 0.90:
            matching = [r for r in ranked if r["shape_expected"]]
            first = matching[0] if matching else ranked[0]
        else:
            first = ranked[0]
        g1 = first["grid"]

        # Attempt 2 should cover a genuinely different hypothesis. Prefer a
        # different solver family when its score is reasonably competitive.
        remaining = [r for r in ranked if not exact_grid(r["grid"], g1)]
        if not remaining:
            return g1, copy.deepcopy(g1), ranked

        if self.shape_confidence >= 0.90:
            shape_remaining = [r for r in remaining if r["shape_expected"]]
            if shape_remaining:
                remaining = shape_remaining

        first_fams = set(first["families"])
        diverse = [r for r in remaining if not set(r["families"]).issubset(first_fams)]
        if diverse and diverse[0]["final_score"] >= remaining[0]["final_score"] - 1.25:
            second = diverse[0]
        else:
            second = remaining[0]
        return g1, second["grid"], ranked

# =============================================================================
# ROUTING
# =============================================================================

def router_detail(decisions: Dict[str, Any], stage: str) -> Optional[Dict[str, Any]]:
    x = decisions.get(stage)
    return x if isinstance(x, dict) else None


def router_bool(decisions: Dict[str, Any], stage: str) -> bool:
    x = router_detail(decisions, stage)
    return bool(x and x.get("decision"))


def strong_fast_or_cheap_stop(
    fast_result: Dict[str, Any],
    fast_pred: Optional[Grid],
    cheap_pred: Optional[Grid],
    cheap_feats: Dict[str, float],
    initial_decisions: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    Conservative stop gate for quality mode.

    We never rely on a low learned threshold alone.  A learned stop prediction
    must be corroborated by solver evidence.
    """
    fast_stop = router_bool(initial_decisions, "symbolic_fast_correct")
    cheap_stop = router_bool(initial_decisions, "qlora_cheap_correct")

    if (
        fast_stop
        and fast_pred is not None
        and cheap_pred is not None
        and exact_grid(fast_pred, cheap_pred)
    ):
        return True, "fast_and_cheap_agree"

    # V5: symbolic-only confidence never stops QUALITY inference. Exact train
    # programs can overfit; require QLoRA corroboration or strong QLoRA consensus.

    if cheap_stop and cheap_pred is not None:
        valid_rate = safe_float(cheap_feats.get("qlora_cheap_valid_rate", 0.0))
        top_share = safe_float(cheap_feats.get("qlora_cheap_top_share", 0.0))
        if valid_rate >= 0.75 and top_share >= 0.75:
            return True, "strong_qlora_cheap"

    return False, "not_corroborated"


def decide_expensive_stages(
    routing_mode: str,
    initial_decisions: Dict[str, Any],
    strong_stop: bool,
) -> Tuple[bool, bool]:
    deep_gain = router_bool(initial_decisions, "symbolic_deep_gain")
    d4_gain = router_bool(initial_decisions, "d4_gain")

    if routing_mode == "exhaustive":
        return True, True

    if routing_mode == "speed":
        if strong_stop:
            return False, False
        return deep_gain, d4_gain

    # QUALITY:
    #  - trusted/corroborated stop + no predicted gain => stop
    #  - otherwise run predicted gain stages
    #  - if router predicts neither gain but cannot corroborate a stop, hedge
    #    by running both DEEP and D4.
    if strong_stop and not deep_gain and not d4_gain:
        return False, False

    if deep_gain or d4_gain:
        return deep_gain, d4_gain

    return True, True


def d4_is_ambiguous(
    d4_feats: Dict[str, float],
    fast_pred: Optional[Grid],
    deep_pred: Optional[Grid],
    d4_pred: Optional[Grid],
) -> bool:
    if d4_pred is None:
        return True
    if safe_float(d4_feats.get("qlora_d4_valid_rate", 0.0)) < 0.75:
        return True
    if safe_float(d4_feats.get("qlora_d4_top_share", 0.0)) < 0.50:
        return True
    if fast_pred is not None and not exact_grid(fast_pred, d4_pred):
        if deep_pred is None or not exact_grid(deep_pred, d4_pred):
            return True
    return False


# =============================================================================
# SOLVER
# =============================================================================

def clean_generation_config(solver) -> None:
    gc = getattr(solver.model, "generation_config", None)
    if gc is None:
        return
    try:
        gc.do_sample = False
        for name in ("temperature", "top_p", "top_k", "min_p", "typical_p"):
            if hasattr(gc, name):
                setattr(gc, name, None)
    except Exception:
        pass


def _balanced_list_candidates(text: str) -> List[Any]:
    """Extract balanced [[...]] fragments for JSON/Python-list outputs."""
    out = []
    starts = [m.start() for m in re.finditer(r"\[\s*\[", text)]
    for s in starts[-12:]:
        depth = 0
        end = None
        in_string = False
        quote = None
        escape = False
        for i in range(s, min(len(text), s + 10000)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_string = False
                continue
            if ch in ("'", '"'):
                in_string = True
                quote = ch
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            continue
        frag = text[s:end]
        try:
            val = ast.literal_eval(frag)
        except Exception:
            try:
                val = json.loads(frag)
            except Exception:
                continue
        g = canonical_grid(val)
        if g is not None:
            out.append(g)
    return out


def _parse_numeric_row(line: str) -> Optional[List[int]]:
    s = line.strip()
    if not s:
        return None
    # Markdown/code wrappers only; do not scrape arbitrary prose numbers.
    s = re.sub(r"^```(?:json|python|text)?\s*", "", s, flags=re.I)
    s = re.sub(r"```\s*$", "", s)
    s = re.sub(r"^(?:[-*+]\s+)", "", s)
    s = s.strip()

    # [0,1,2], [0 1 2], 012, 0 1 2, 0,1,2
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        toks = re.findall(r"\d+", inner)
        if toks and all(len(t) == 1 for t in toks):
            cleaned = re.sub(r"[0-9,\s]", "", inner)
            if cleaned == "":
                return [int(t) for t in toks]
        return None

    if re.fullmatch(r"[0-9]+", s):
        return [int(ch) for ch in s]
    if re.fullmatch(r"[0-9](?:[\s,]+[0-9])+", s):
        return [int(x) for x in re.findall(r"[0-9]", s)]
    return None


def parse_grid_robust(
    text: str,
    expected_shapes: Optional[Dict[Tuple[int, int], float]] = None,
) -> Tuple[Optional[Grid], Dict[str, Any]]:
    """Robustly parse a generated grid without accepting malformed values."""
    original = text or ""
    work = original.split("</think>")[-1] if "</think>" in original else original
    work = work.replace("<|im_end|>", "\n").replace("<|endoftext|>", "\n")
    expected_shapes = expected_shapes or {}

    candidates: List[Tuple[Grid, str, int]] = []
    for g in _balanced_list_candidates(work):
        candidates.append((g, "nested_list", len(work)))

    current: List[List[int]] = []
    blocks: List[List[List[int]]] = []
    block_pos: List[int] = []
    numeric_lines = []

    def flush(pos: int):
        nonlocal current
        if current:
            widths = {len(r) for r in current}
            if len(widths) == 1:
                g = canonical_grid(current)
                if g is not None:
                    blocks.append(g)
                    block_pos.append(pos)
        current = []

    lines = work.splitlines()
    for idx, raw in enumerate(lines):
        row = _parse_numeric_row(raw)
        if row is None:
            flush(idx)
            continue
        numeric_lines.append((idx, len(row)))
        if current and len(row) != len(current[0]):
            flush(idx)
        current.append(row)
    flush(len(lines))

    for g, pos in zip(blocks, block_pos):
        candidates.append((g, "row_block", pos))

    if not candidates:
        return None, {
            "parser": "none",
            "n_candidates": 0,
            "expected_shapes": [list(x) for x in expected_shapes],
        }

    def score(item):
        g, kind, pos = item
        sh = (len(g), len(g[0]))
        exp = expected_shapes.get(sh, 0.0)
        # Expected shape dominates; then area; then later output block.
        return (10_000.0 * exp + len(g) * len(g[0]), pos, kind == "nested_list")

    candidates.sort(key=score, reverse=True)
    g, kind, _ = candidates[0]
    sh = (len(g), len(g[0]))
    best_conf = strongest_shape_confidence(expected_shapes)
    suspect = bool(best_conf >= 0.90 and sh not in expected_shapes)

    return g, {
        "parser": kind,
        "n_candidates": len(candidates),
        "shape": list(sh),
        "expected_shapes": {f"{h}x{w}": c for (h, w), c in expected_shapes.items()},
        "parse_suspect": suspect,
        "numeric_lines": numeric_lines[-8:],
    }


class SafeQLoRASolver:
    """Wrapper around the tested V4.4 loader with V5 decoding safety."""

    def __init__(
        self,
        B,
        model_path: Path,
        adapter_path: Path,
        gpu_index: int,
        attn_implementation: str,
        max_prompt_tokens: int,
        max_new_tokens: int,
        max_new_tokens_retry: int,
        collect_logprobs: bool,
        load_mode: str,
    ):
        self.B = B
        self.primary_limit = int(max_new_tokens)
        self.retry_limit = max(int(max_new_tokens_retry), self.primary_limit)
        self.collect_logprobs = bool(collect_logprobs)
        self.inner = B.FrozenQLoRASolver(
            model_path=model_path,
            adapter_path=adapter_path,
            gpu_index=gpu_index,
            attn_implementation=attn_implementation,
            max_prompt_tokens=max_prompt_tokens,
            max_new_tokens=max_new_tokens,
            collect_logprobs=collect_logprobs,
            load_mode=load_mode,
        )
        self.model = self.inner.model
        self.tokenizer = self.inner.tokenizer
        self.device = self.inner.device
        clean_generation_config(self)

    def _decode_once(self, demos, query, limit: int) -> Dict[str, Any]:
        import numpy as np
        import torch

        messages = self.B.build_messages(demos, query)
        input_ids = self.inner._encode_messages(messages)
        prompt_len = int(input_ids.shape[-1])
        attention_mask = torch.ones_like(input_ids)
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(limit),
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if self.collect_logprobs:
            kwargs.update(return_dict_in_generate=True, output_scores=True)

        t0 = time.time()
        try:
            with torch.inference_mode():
                out = self.model.generate(**kwargs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            keep = min(prompt_len, 4096)
            input_ids = input_ids[:, -keep:]
            attention_mask = torch.ones_like(input_ids)
            kwargs["input_ids"] = input_ids
            kwargs["attention_mask"] = attention_mask
            prompt_len = int(input_ids.shape[-1])
            with torch.inference_mode():
                out = self.model.generate(**kwargs)
        runtime = time.time() - t0

        if self.collect_logprobs:
            seq = out.sequences
            generated = seq[:, prompt_len:]
            text = self.tokenizer.decode(generated[0], skip_special_tokens=False)
            lp = []
            for step, logits in enumerate(out.scores):
                if step >= generated.shape[1]:
                    break
                token_id = int(generated[0, step])
                v = torch.log_softmax(logits[0].float(), dim=-1)[token_id]
                lp.append(float(v.item()))
            mean_logprob = float(np.mean(lp)) if lp else 0.0
        else:
            seq = out
            generated = seq[:, prompt_len:]
            text = self.tokenizer.decode(generated[0], skip_special_tokens=False)
            mean_logprob = 0.0

        eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple, set)) else [eos])
        last_id = int(generated[0, -1]) if generated.shape[-1] else -1
        finished_eos = last_id in eos_ids
        hit_limit = int(generated.shape[-1]) >= int(limit) and not finished_eos

        expected = infer_expected_shapes(demos, query)
        grid, parse_meta = parse_grid_robust(text, expected)
        return {
            "grid": grid,
            "valid": bool(grid is not None and valid_grid(grid)),
            "mean_logprob": mean_logprob,
            "runtime_s": float(runtime),
            "prompt_tokens": prompt_len,
            "generated_tokens": int(generated.shape[-1]),
            "text_tail": text[-3000:],
            "finished_eos": bool(finished_eos),
            "hit_token_limit": bool(hit_limit),
            "parse_meta": parse_meta,
            "parse_suspect": bool(parse_meta.get("parse_suspect", False)),
            "expected_shapes": expected,
        }

    def generate(self, demos, query) -> Dict[str, Any]:
        first = self._decode_once(demos, query, self.primary_limit)
        need_retry = (
            first.get("hit_token_limit", False)
            or not first.get("valid", False)
            or first.get("parse_suspect", False)
        )
        if not need_retry or self.retry_limit <= self.primary_limit:
            first["retried"] = False
            return first

        try:
            second = self._decode_once(demos, query, self.retry_limit)
            second["retried"] = True
            second["retry_from_tokens"] = self.primary_limit
            second["runtime_s"] = safe_float(first.get("runtime_s")) + safe_float(second.get("runtime_s"))

            # Prefer valid expected-shape retry; otherwise valid non-suspect;
            # otherwise keep whichever valid parse we have.
            def quality(r):
                g = r.get("grid")
                sh = grid_shape(g)
                exp = r.get("expected_shapes") or {}
                return (
                    int(bool(r.get("valid"))),
                    safe_float(exp.get(sh, 0.0)) if sh is not None else 0.0,
                    int(not r.get("parse_suspect", False)),
                    int(bool(r.get("finished_eos"))),
                    int(r.get("generated_tokens", 0)),
                )
            return second if quality(second) >= quality(first) else {**first, "retried": True}
        except Exception as e:
            first["retried"] = True
            first["retry_error"] = repr(e)
            return first


def run_d4_views_safe(B, solver, demos, query, ops: Sequence[int]) -> List[Dict[str, Any]]:
    """V5 D4 runner preserving decode diagnostics and strict inverse integrity."""
    views = []
    for op in ops:
        td, tq = B.transformed_instance_d4(demos, query, op)
        res = solver.generate(td, tq)
        pred = res.get("grid")
        if pred is not None:
            try:
                pred = B.d4_transform(pred, B.inverse_d4_op(op))
                pred = canonical_grid(pred)
            except Exception:
                pred = None
        views.append({
            "name": B.D4_NAMES[op],
            "op": op,
            "grid": pred,
            "valid": bool(pred is not None and valid_grid(pred)),
            "mean_logprob": safe_float(res.get("mean_logprob", 0.0)),
            "runtime_s": safe_float(res.get("runtime_s", 0.0)),
            "prompt_tokens": int(res.get("prompt_tokens", 0) or 0),
            "generated_tokens": int(res.get("generated_tokens", 0) or 0),
            "text_tail": res.get("text_tail", ""),
            "hit_token_limit": bool(res.get("hit_token_limit", False)),
            "retried": bool(res.get("retried", False)),
            "parse_suspect": bool(res.get("parse_suspect", False)),
            "parse_meta": res.get("parse_meta", {}),
        })
    return views


def run_color_views_safe(B, solver, demos, query, maps: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
    """V5 color runner preserving decode diagnostics and inverse integrity."""
    views = []
    for i, cmap in enumerate(maps):
        td, tq = B.transformed_instance_color(demos, query, cmap)
        res = solver.generate(td, tq)
        pred = res.get("grid")
        if pred is not None:
            try:
                pred = B.recolor_grid(pred, B.invert_color_map(cmap))
                pred = canonical_grid(pred)
            except Exception:
                pred = None
        views.append({
            "name": f"color_{i}",
            "grid": pred,
            "valid": bool(pred is not None and valid_grid(pred)),
            "mean_logprob": safe_float(res.get("mean_logprob", 0.0)),
            "runtime_s": safe_float(res.get("runtime_s", 0.0)),
            "prompt_tokens": int(res.get("prompt_tokens", 0) or 0),
            "generated_tokens": int(res.get("generated_tokens", 0) or 0),
            "text_tail": res.get("text_tail", ""),
            "hit_token_limit": bool(res.get("hit_token_limit", False)),
            "retried": bool(res.get("retried", False)),
            "parse_suspect": bool(res.get("parse_suspect", False)),
            "parse_meta": res.get("parse_meta", {}),
        })
    return views

def solve_one_query(
    B,
    policy,
    solver,
    task_id: str,
    query_index: int,
    demos: List[Dict[str, Any]],
    query: Grid,
    args,
) -> Dict[str, Any]:
    t_total = time.time()

    pool = CandidatePool(demos, query)
    features: Dict[str, float] = {}
    route: Dict[str, Any] = {
        "task_id": task_id,
        "query_index": int(query_index),
        "routing_mode": args.routing_mode,
    }
    timings: Dict[str, float] = {}

    # -----------------------------------------------------------------
    # 1) SYMBOLIC FAST
    # -----------------------------------------------------------------
    t0 = time.time()
    fast_result = B.advanced_symbolic_solve(
        demos,
        query,
        "fast",
        loo_validate=False,
    )
    timings["symbolic_fast_s"] = time.time() - t0
    fast_pred = fast_result.get("candidate")
    pool.add_symbolic_result(
        fast_result,
        stage="fast",
        winner_weight=2.2,
        alt_weight=0.55,
        enabled=not args.disable_symbolic_candidates,
    )

    # -----------------------------------------------------------------
    # 2) QLoRA CHEAP = identity + rot90 + rot180 + flip-H
    # -----------------------------------------------------------------
    t0 = time.time()
    cheap_views = run_d4_views_safe(
        B,
        solver,
        demos,
        query,
        B.CHEAP_D4_OPS,
    )
    timings["qlora_cheap_s"] = time.time() - t0

    features, fast_pred, cheap_pred, cheap_feats = build_pre_router_features(
        B,
        demos,
        query,
        fast_result,
        cheap_views,
    )

    pool.add_views(cheap_views, family="qlora", base_weight=1.45)
    pool.add_consensus(
        cheap_pred,
        family="qlora",
        source="qlora_cheap_consensus",
        top_share=safe_float(cheap_feats.get("qlora_cheap_top_share", 0.0)),
        weight=2.4,
    )

    # -----------------------------------------------------------------
    # 3) INITIAL META-ROUTING
    # -----------------------------------------------------------------
    initial = policy.initial_decisions(features)
    route["initial"] = initial

    corroborated_stop, stop_reason = strong_fast_or_cheap_stop(
        fast_result,
        fast_pred,
        cheap_pred,
        cheap_feats,
        initial,
    )

    # Speed mode trusts the learned STOP routers directly. Quality mode uses
    # the safer corroborated stop gate because a false positive stop is costly.
    if args.routing_mode == "speed":
        effective_stop = (
            router_bool(initial, "symbolic_fast_correct")
            or router_bool(initial, "qlora_cheap_correct")
        )
        if effective_stop and not corroborated_stop:
            stop_reason = "learned_stop_speed_mode"
    else:
        effective_stop = corroborated_stop

    route["strong_stop"] = bool(effective_stop)
    route["corroborated_stop"] = bool(corroborated_stop)
    route["stop_reason"] = stop_reason

    run_deep, run_d4 = decide_expensive_stages(
        args.routing_mode,
        initial,
        effective_stop,
    )

    # User switches can hard-disable stages.
    if args.disable_deep:
        run_deep = False
    if args.disable_d4:
        run_d4 = False

    route["run_deep_initial"] = bool(run_deep)
    route["run_d4_initial"] = bool(run_d4)

    deep_result = None
    deep_pred = None
    ultra_result = None
    ultra_pred = None
    all_d4_views = list(cheap_views)
    d4_pred = None
    d4_feats: Dict[str, float] = {}

    # -----------------------------------------------------------------
    # 4) SYMBOLIC DEEP
    # -----------------------------------------------------------------
    if run_deep:
        t0 = time.time()
        deep_result = B.advanced_symbolic_solve(
            demos,
            query,
            "deep",
            loo_validate=False,
        )
        timings["symbolic_deep_s"] = time.time() - t0
        deep_pred = add_deep_features(B, features, fast_pred, deep_result)
        pool.add_symbolic_result(
            deep_result,
            stage="deep",
            winner_weight=2.8,
            alt_weight=0.70,
            enabled=not args.disable_symbolic_candidates,
        )

        # Optional ULTRA only when a trained gain-router exists and asks for it.
        ultra_decisions = policy.after_deep(features)
        route["after_deep"] = ultra_decisions

        run_ultra = False
        if args.ultra_mode == "always":
            run_ultra = True
        elif args.ultra_mode == "auto":
            run_ultra = router_bool(ultra_decisions, "symbolic_ultra_gain")

        if run_ultra and not args.disable_ultra:
            t0 = time.time()
            ultra_result = B.advanced_symbolic_solve(
                demos,
                query,
                "ultra",
                loo_validate=False,
            )
            timings["symbolic_ultra_s"] = time.time() - t0
            ultra_pred = add_ultra_features(
                B,
                features,
                deep_pred,
                ultra_result,
            )
            pool.add_symbolic_result(
                ultra_result,
                stage="ultra",
                winner_weight=3.0,
                alt_weight=0.75,
                enabled=not args.disable_symbolic_candidates,
            )
            route["run_ultra"] = True
        else:
            route["run_ultra"] = False

    # -----------------------------------------------------------------
    # QUALITY HEDGE:
    # If only DEEP was requested but it strongly disagrees with the existing
    # evidence, let D4 adjudicate.
    # -----------------------------------------------------------------
    if (
        args.routing_mode == "quality"
        and run_deep
        and not run_d4
        and not args.disable_d4
    ):
        deep_conflict = (
            deep_pred is None
            or (
                cheap_pred is not None
                and not exact_grid(deep_pred, cheap_pred)
                and (
                    fast_pred is None
                    or not exact_grid(deep_pred, fast_pred)
                )
            )
        )
        if deep_conflict:
            run_d4 = True
            route["quality_hedge_d4"] = True

    # -----------------------------------------------------------------
    # 5) FULL D4
    # Cheap views are reused. Generate only the four missing transforms.
    # -----------------------------------------------------------------
    if run_d4:
        remaining_ops = [
            op for op in B.FULL_D4_OPS
            if op not in set(B.CHEAP_D4_OPS)
        ]
        t0 = time.time()
        extra_views = run_d4_views_safe(
            B,
            solver,
            demos,
            query,
            remaining_ops,
        )
        timings["qlora_d4_extra_s"] = time.time() - t0
        all_d4_views.extend(extra_views)

        d4_pred, d4_feats = add_d4_features(
            B,
            features,
            all_d4_views,
            fast_pred,
            deep_pred,
        )

        pool.add_views(extra_views, family="qlora", base_weight=1.50)
        pool.add_consensus(
            d4_pred,
            family="qlora",
            source="qlora_d4_consensus",
            top_share=safe_float(d4_feats.get("qlora_d4_top_share", 0.0)),
            weight=3.35,
        )
        route["run_d4"] = True
    else:
        route["run_d4"] = False

    # -----------------------------------------------------------------
    # QUALITY HEDGE:
    # If only D4 was requested and D4 is weak/conflicting, run DEEP.
    # This happens after D4, but the DEEP router itself was still asked only
    # with leakage-safe pre-DEEP features.
    # -----------------------------------------------------------------
    if (
        args.routing_mode == "quality"
        and run_d4
        and not run_deep
        and not args.disable_deep
        and d4_is_ambiguous(d4_feats, fast_pred, None, d4_pred)
    ):
        t0 = time.time()
        deep_result = B.advanced_symbolic_solve(
            demos,
            query,
            "deep",
            loo_validate=False,
        )
        timings["symbolic_deep_hedge_s"] = time.time() - t0
        deep_pred = add_deep_features(B, features, fast_pred, deep_result)
        pool.add_symbolic_result(
            deep_result,
            stage="deep",
            winner_weight=2.8,
            alt_weight=0.70,
            enabled=not args.disable_symbolic_candidates,
        )
        features["cross_symbolic_deep_d4_agree"] = float(
            deep_pred is not None
            and d4_pred is not None
            and exact_grid(deep_pred, d4_pred)
        )
        route["quality_hedge_deep"] = True

    # -----------------------------------------------------------------
    # 6) COLOR AUGMENTATION
    # The trained color_gain router expects full-D4/deep evidence. Therefore
    # color routing is only asked after full D4 has actually run.
    # -----------------------------------------------------------------
    color_views = []
    color_pred = None
    if run_d4 and not args.disable_color and args.color_permutations > 0:
        color_decisions = policy.before_color(features)
        route["before_color"] = color_decisions
        color_gain = router_bool(color_decisions, "color_gain")

        if args.routing_mode == "exhaustive":
            run_color = True
        elif args.routing_mode == "speed":
            run_color = color_gain
        else:
            # QUALITY: router-positive OR evidence remains ambiguous.
            run_color = color_gain or d4_is_ambiguous(
                d4_feats,
                fast_pred,
                deep_pred,
                d4_pred,
            )

        if run_color:
            seed_material = f"{task_id}:{query_index}:{args.seed}"
            cmap_seed = int(
                hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:12],
                16,
            )
            maps = B.deterministic_color_maps(
                cmap_seed,
                args.color_permutations,
            )
            t0 = time.time()
            color_views = run_color_views_safe(
                B,
                solver,
                demos,
                query,
                maps,
            )
            timings["qlora_color_s"] = time.time() - t0

            color_pred, color_feats = add_color_features(
                B,
                features,
                color_views,
                fast_pred,
                deep_pred,
                d4_pred,
            )
            pool.add_views(color_views, family="color", base_weight=1.20)
            pool.add_consensus(
                color_pred,
                family="color",
                source="qlora_color_consensus",
                top_share=safe_float(
                    color_feats.get("qlora_color_top_share", 0.0)
                ),
                weight=2.1,
            )
            route["run_color"] = True
        else:
            route["run_color"] = False
    else:
        route["run_color"] = False

    # -----------------------------------------------------------------
    # 7) FINAL TOP-2 RANKING
    # -----------------------------------------------------------------
    attempt_1, attempt_2, ranked = pool.top2()

    # Keep audit compact enough for Kaggle outputs.
    top_audit = []
    for row in ranked[:10]:
        top_audit.append(
            {
                "grid": row["grid"],
                "final_score": row["final_score"],
                "raw_score": row["raw_score"],
                "families": row["families"],
                "sources": row["sources"][:30],
            }
        )

    timings["total_s"] = time.time() - t_total

    return {
        "task_id": task_id,
        "query_index": int(query_index),
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "route": route,
        "timings": timings,
        "top_candidates": top_audit,
        "diagnostics": {
            "fast_candidate": fast_pred,
            "deep_candidate": deep_pred,
            "ultra_candidate": ultra_pred,
            "cheap_candidate": cheap_pred,
            "d4_candidate": d4_pred,
            "color_candidate": color_pred,
            "cheap_top_share": safe_float(
                cheap_feats.get("qlora_cheap_top_share", 0.0)
            ),
            "d4_top_share": safe_float(
                d4_feats.get("qlora_d4_top_share", 0.0)
            ) if d4_feats else 0.0,
            "n_candidates": len(ranked),
            "expected_shapes": {f"{h}x{w}": c for (h, w), c in pool.expected_shapes.items()},
            "shape_confidence": pool.shape_confidence,
        },
    }


# =============================================================================
# WORKER / MULTI-GPU
# =============================================================================

def build_work_items(challenges: Dict[str, Any]) -> List[Tuple[str, int]]:
    items = []
    for task_id in sorted(challenges):
        task = challenges[task_id]
        for qi in range(task_query_count(task)):
            items.append((task_id, qi))
    return items


def read_done_keys(path: Path) -> set:
    done = set()
    for r in read_jsonl(path):
        try:
            done.add((str(r["task_id"]), int(r["query_index"])))
        except Exception:
            pass
    return done


def worker_main(
    args,
    arc_deep_dir: Path,
    router_root: Path,
    challenge_path: Path,
    run_dir: Path,
):
    rank = env_rank()
    local_rank = env_local_rank()
    world = env_world_size()

    B, runtime_mod, policy_mod = import_arc_modules(arc_deep_dir)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for final QLoRA inference.")

    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank}, but only {torch.cuda.device_count()} CUDA devices visible."
        )

    torch.cuda.set_device(local_rank)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    challenges = select_challenges(load_json(challenge_path), args.task_ids)
    items = build_work_items(challenges)
    assigned = [
        x for i, x in enumerate(items)
        if i % world == rank
    ]

    partial = run_dir / f"rank_{rank:02d}.jsonl"
    if args.overwrite and partial.exists():
        partial.unlink()
    done = read_done_keys(partial)

    # Resolve model/adapter using the same tested builder logic.
    model_path = (
        Path(args.model_path)
        if args.model_path
        else B.find_base_model(Path(args.search_root))
    )
    adapter_path = (
        Path(args.adapter_path)
        if args.adapter_path
        else B.find_adapter([Path(args.search_root)])
    )

    print(
        f"[rank {rank}] GPU={torch.cuda.get_device_name(local_rank)} "
        f"| assigned={len(assigned)} | already_done={len(done)}",
        flush=True,
    )
    print(f"[rank {rank}] base    = {model_path}", flush=True)
    print(f"[rank {rank}] adapter = {adapter_path}", flush=True)
    print(f"[rank {rank}] router  = {router_root}", flush=True)

    solver = SafeQLoRASolver(
        B=B,
        model_path=model_path,
        adapter_path=adapter_path,
        gpu_index=local_rank,
        attn_implementation=args.attn_implementation,
        max_prompt_tokens=args.max_prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        max_new_tokens_retry=args.max_new_tokens_retry,
        collect_logprobs=args.collect_logprobs,
        load_mode=args.load_mode,
    )

    router = runtime_mod.MetaRouterRuntimeV4(router_root)
    policy = policy_mod.AdaptiveRoutingPolicyV4(router)

    print(
        f"[rank {rank}] router stages = {router.available_stages()}",
        flush=True,
    )

    completed_now = 0
    for local_i, (task_id, qi) in enumerate(assigned, start=1):
        key = (task_id, qi)
        if key in done:
            continue

        task = challenges[task_id]
        demos = task.get("train", [])
        query = task["test"][qi]["input"]

        t0 = time.time()
        try:
            rec = solve_one_query(
                B,
                policy,
                solver,
                task_id,
                qi,
                demos,
                query,
                args,
            )
            rec["status"] = "ok"
        except Exception as e:
            # Never lose the whole competition run because one task failed.
            # Use identity as a valid fallback and preserve traceback in audit.
            rec = {
                "task_id": task_id,
                "query_index": int(qi),
                "attempt_1": copy.deepcopy(query),
                "attempt_2": copy.deepcopy(query),
                "route": {"failed": True},
                "timings": {"total_s": time.time() - t0},
                "top_candidates": [],
                "diagnostics": {},
                "status": "error",
                "error": repr(e),
                "traceback": traceback.format_exc()[-5000:],
            }

        append_jsonl(partial, rec)
        completed_now += 1

        if (
            completed_now == 1
            or completed_now % args.log_every == 0
            or local_i == len(assigned)
        ):
            print(
                f"[rank {rank}] {local_i}/{len(assigned)} "
                f"{task_id}[{qi}] status={rec['status']} "
                f"time={rec.get('timings',{}).get('total_s',0):.1f}s",
                flush=True,
            )

    print(
        f"[rank {rank}] complete | new={completed_now} | shard={partial}",
        flush=True,
    )


def maybe_launch_torchrun(
    args,
    arc_deep_dir: Path,
    router_root: Path,
    challenge_path: Path,
    run_dir: Path,
) -> bool:
    if not is_parent_process():
        return False
    if args.no_auto_torchrun:
        return False

    import torch

    ngpu = torch.cuda.device_count()
    nproc = min(int(args.num_gpus), int(ngpu))
    if nproc <= 1:
        return False

    script = str(Path(__file__).resolve())

    # Forward exact user CLI and add internal resolved values. Avoid duplicates
    # for internal-only arguments.
    forwarded = [
        x for x in sys.argv[1:]
        if x not in {"--no_auto_torchrun"}
    ]

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(nproc),
        script,
        *forwarded,
        "--no_auto_torchrun",
        "--arc_deep_dir",
        str(arc_deep_dir),
        "--router_root",
        str(router_root),
        "--challenge_path",
        str(challenge_path),
        "--run_dir",
        str(run_dir),
        "--model_path",
        str(args.model_path),
        "--adapter_path",
        str(args.adapter_path),
        "--split",
        str(args.split),
    ]

    print(
        f"[launcher] {nproc} CUDA GPUs -> independent ARC workers",
        flush=True,
    )
    try:
        import shlex
        print("[launcher]", shlex.join(cmd), flush=True)
    except Exception:
        print("[launcher]", " ".join(cmd), flush=True)

    subprocess.run(cmd, check=True)
    return True


# =============================================================================
# MERGE / SUBMISSION / SCORE
# =============================================================================

def normalize_solution_grid(x: Any) -> Optional[Grid]:
    g = canonical_grid(x)
    if g is not None:
        return g
    if isinstance(x, dict):
        for k in ("output", "answer", "grid"):
            if k in x:
                g = canonical_grid(x[k])
                if g is not None:
                    return g
    return None


def build_submission_template(
    challenges: Dict[str, Any],
    sample_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build ONLY from runtime challenge IDs. Never from public sample."""
    return {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in task.get("test", [])
        ]
        for task_id, task in challenges.items()
    }


def validate_submission_strict(
    submission: Dict[str, Any],
    challenges: Dict[str, Any],
) -> Dict[str, int]:
    if not isinstance(submission, dict):
        raise TypeError("submission root must be dict")

    expected_ids = set(challenges)
    actual_ids = set(submission)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            f"TASK ID MISMATCH: missing={len(missing)} {missing[:10]} | "
            f"extra={len(extra)} {extra[:10]}"
        )

    n_outputs = 0
    n_cells = 0
    for task_id, task in challenges.items():
        preds = submission[task_id]
        if not isinstance(preds, list):
            raise TypeError(f"{task_id}: predictions must be list")
        expected_n = len(task.get("test", []))
        if len(preds) != expected_n:
            raise ValueError(
                f"{task_id}: expected {expected_n} test outputs, got {len(preds)}"
            )
        for qi, pred in enumerate(preds):
            if not isinstance(pred, dict):
                raise TypeError(f"{task_id}[{qi}]: prediction must be dict")
            if set(pred) != {"attempt_1", "attempt_2"}:
                raise ValueError(
                    f"{task_id}[{qi}]: keys must be exactly attempt_1/attempt_2, "
                    f"got {sorted(pred)}"
                )
            for attempt in ("attempt_1", "attempt_2"):
                g = pred[attempt]
                if not isinstance(g, list) or not (1 <= len(g) <= 30):
                    raise ValueError(f"{task_id}[{qi}]/{attempt}: invalid row count")
                if not all(isinstance(r, list) and r for r in g):
                    raise ValueError(f"{task_id}[{qi}]/{attempt}: empty/non-list row")
                w = len(g[0])
                if not (1 <= w <= 30) or any(len(r) != w for r in g):
                    raise ValueError(f"{task_id}[{qi}]/{attempt}: ragged/invalid width")
                for r in g:
                    for x in r:
                        # Kaggle schema expects integer colors, not bool/float/np scalar.
                        if type(x) is not int:
                            raise TypeError(
                                f"{task_id}[{qi}]/{attempt}: non-Python-int {x!r} ({type(x)})"
                            )
                        if not (0 <= x <= 9):
                            raise ValueError(
                                f"{task_id}[{qi}]/{attempt}: invalid color {x}"
                            )
                n_cells += len(g) * w
            n_outputs += 1
    return {"n_tasks": len(challenges), "n_outputs": n_outputs, "n_cells_attempt_pairs": n_cells}


def atomic_write_submission(
    output_path: Path,
    submission: Dict[str, Any],
    challenges: Dict[str, Any],
) -> Dict[str, int]:
    stats = validate_submission_strict(submission, challenges)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".building")
    if tmp.exists():
        tmp.unlink()
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(
            submission,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        f.flush()
        os.fsync(f.fileno())

    # Reload the exact bytes that Kaggle will see and validate again.
    reloaded = load_json(tmp)
    validate_submission_strict(reloaded, challenges)
    tmp.replace(output_path)
    return stats


def score_records(
    submission: Dict[str, Any],
    solutions_path: Optional[Path],
) -> Optional[Dict[str, Any]]:
    if solutions_path is None or not solutions_path.exists():
        return None
    sols = load_json(solutions_path)
    n = a1 = any2 = 0
    task_score_total = 0.0
    per_task = {}

    for task_id, preds in submission.items():
        truth_list = sols.get(task_id)
        if not isinstance(truth_list, list):
            continue
        task_n = task_ok1 = task_ok2 = 0
        for i, truth_raw in enumerate(truth_list[:len(preds)]):
            truth = normalize_solution_grid(truth_raw)
            if truth is None:
                continue
            p1 = normalize_solution_grid(preds[i].get("attempt_1"))
            p2 = normalize_solution_grid(preds[i].get("attempt_2"))
            ok1 = exact_grid(p1, truth)
            ok2 = ok1 or exact_grid(p2, truth)
            n += 1
            task_n += 1
            a1 += int(ok1)
            any2 += int(ok2)
            task_ok1 += int(ok1)
            task_ok2 += int(ok2)
        if task_n:
            frac = task_ok2 / task_n
            task_score_total += frac
            per_task[task_id] = {
                "n": task_n,
                "attempt1_correct": task_ok1,
                "top2_correct": task_ok2,
                "task_fraction_score": frac,
            }
    if n == 0:
        return None
    return {
        "n_scored_tasks": len(per_task),
        "n_queries": n,
        "attempt1_accuracy": a1 / n,
        "top2_accuracy": any2 / n,
        "attempt1_correct": a1,
        "top2_correct": any2,
        "arc_task_score_total": task_score_total,
        "arc_task_score_mean": task_score_total / max(len(per_task), 1),
        "per_task": per_task,
    }


def merge_run(
    args,
    challenge_path: Path,
    sample_path: Optional[Path],
    solution_path: Optional[Path],
    run_dir: Path,
) -> Path:
    challenges = select_challenges(load_json(challenge_path), args.task_ids)
    expected = build_work_items(challenges)
    rec_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    all_rows = []

    for p in sorted(run_dir.glob("rank_*.jsonl")):
        for r in read_jsonl(p):
            try:
                key = (str(r["task_id"]), int(r["query_index"]))
            except Exception:
                continue
            rec_map[key] = r

    missing = [k for k in expected if k not in rec_map]
    extras = [k for k in rec_map if k not in set(expected)]
    if missing:
        raise RuntimeError(
            f"Cannot merge: missing {len(missing)} query results; first={missing[:10]}"
        )
    if extras:
        print(f"[merge] ignoring {len(extras)} stale non-runtime records", flush=True)

    # Build from runtime challenge set ONLY.
    submission = build_submission_template(challenges, None)
    for task_id, qi in expected:
        r = rec_map[(task_id, qi)]
        a1 = canonical_grid(r.get("attempt_1"))
        a2 = canonical_grid(r.get("attempt_2"))
        if a1 is None:
            # Valid fallback: identity query. This preserves format even when a
            # single solver task throws an exception.
            a1 = canonical_grid(challenges[task_id]["test"][qi]["input"]) or [[0]]
        if a2 is None:
            a2 = copy.deepcopy(a1)
        submission[task_id][qi] = {"attempt_1": a1, "attempt_2": a2}
        all_rows.append(r)

    output_submission = Path(args.submission_path)
    validation_stats = atomic_write_submission(output_submission, submission, challenges)

    audit_path = run_dir / "routing_audit.jsonl"
    if audit_path.exists():
        audit_path.unlink()
    for r in all_rows:
        append_jsonl(audit_path, r)

    errors = [r for r in all_rows if r.get("status") != "ok"]
    stage_counts = Counter()
    for r in all_rows:
        route = r.get("route", {})
        if route.get("run_deep_initial") or route.get("quality_hedge_deep"):
            stage_counts["deep"] += 1
        if route.get("run_d4"):
            stage_counts["d4"] += 1
        if route.get("run_color"):
            stage_counts["color"] += 1
        if route.get("run_ultra"):
            stage_counts["ultra"] += 1
        if route.get("strong_stop"):
            stage_counts["strong_stop"] += 1

    times = [safe_float(r.get("timings", {}).get("total_s", 0.0)) for r in all_rows]
    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "split": args.split,
        "challenge_path": str(challenge_path),
        "runtime_fingerprint": challenge_content_fingerprint(challenges),
        "submission_path": str(output_submission),
        "run_dir": str(run_dir),
        "n_tasks": len(challenges),
        "n_queries": len(all_rows),
        "n_errors_with_valid_fallback": len(errors),
        "stage_counts": dict(stage_counts),
        "submission_validation": validation_stats,
        "mean_query_s": sum(times) / max(len(times), 1),
        "max_query_s": max(times) if times else 0.0,
    }
    if args.score:
        summary["score"] = score_records(submission, solution_path)
    dump_json(run_dir / "run_summary.json", summary, indent=2)

    print("\n=== ARC FINAL V5 SAFE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"\nSubmission: {output_submission}", flush=True)
    print(f"Audit     : {audit_path}", flush=True)
    print("[submission] STRICT FORMAT VALIDATION PASSED", flush=True)
    return output_submission

# =============================================================================
# PREFLIGHT
# =============================================================================

def preflight(
    args,
    arc_deep_dir: Path,
    router_root: Path,
    challenge_path: Path,
) -> Dict[str, Any]:
    all_challenges = load_json(challenge_path)
    challenges = select_challenges(all_challenges, args.task_ids)
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError(f"Invalid challenge JSON: {challenge_path}")

    n_queries = 0
    for task_id, task in challenges.items():
        if "train" not in task or "test" not in task:
            raise ValueError(f"{task_id}: missing train/test")
        for i, p in enumerate(task["train"]):
            if not valid_grid(p.get("input")) or not valid_grid(p.get("output")):
                raise ValueError(f"{task_id}/train/{i}: invalid grid")
        for i, p in enumerate(task["test"]):
            if not valid_grid(p.get("input")):
                raise ValueError(f"{task_id}/test/{i}: invalid input")
        n_queries += len(task["test"])

    # Import runtime only; do not load every model in the parent.
    _, runtime_mod, _ = import_arc_modules(arc_deep_dir)
    runtime = runtime_mod.MetaRouterRuntimeV4(router_root)
    stages = runtime.available_stages()

    needed = {
        "symbolic_fast_correct",
        "qlora_cheap_correct",
        "symbolic_deep_gain",
        "d4_gain",
        "color_gain",
    }
    missing = sorted(needed - set(stages))

    info = {
        "arc_deep_dir": str(arc_deep_dir),
        "router_root": str(router_root),
        "challenge_path": str(challenge_path),
        "n_tasks": len(challenges),
        "n_queries": n_queries,
        "runtime_fingerprint": challenge_content_fingerprint(challenges),
        "router_stages": stages,
        "missing_recommended_routers": missing,
    }

    print("=== PREFLIGHT ===", flush=True)
    print(json.dumps(info, indent=2), flush=True)
    if missing:
        print(
            "[preflight] WARNING: missing recommended routers; "
            "the policy will fall back to quality heuristics where possible.",
            flush=True,
        )

    return info


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--split", choices=["training", "evaluation", "test"], default="test")

    # Paths
    p.add_argument("--arc_deep_dir", type=str, default=None)
    p.add_argument("--router_root", type=str, default=None)
    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--adapter_path", type=str, default=None)
    p.add_argument("--challenge_path", type=str, default=None)
    p.add_argument("--solution_path", type=str, default=None)
    # Kept only for backward CLI compatibility; V5 intentionally ignores it.
    p.add_argument("--sample_submission", type=str, default=None)
    p.add_argument("--search_root", type=str, default="/kaggle/input")

    # Output / resume
    p.add_argument("--output_root", type=str, default="/kaggle/working/arc_final_v5_safe")
    p.add_argument("--submission_path", type=str, default=None)
    p.add_argument("--run_dir", type=str, default=None)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")

    # Optional evaluation smoke subset. Forbidden for competition TEST.
    p.add_argument(
        "--task_ids",
        type=str,
        default=None,
        help="Comma-separated task IDs for training/evaluation regression only.",
    )

    # GPU / model
    p.add_argument("--num_gpus", type=int, default=4)
    p.add_argument("--no_auto_torchrun", action="store_true")
    p.add_argument("--load_mode", choices=["auto", "4bit", "bf16"], default="bf16")
    p.add_argument("--attn_implementation", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--max_prompt_tokens", type=int, default=7168)
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=3072,
        help="Primary decode budget. V4 used 1536 and could truncate large grids.",
    )
    p.add_argument(
        "--max_new_tokens_retry",
        type=int,
        default=4096,
        help="Retry budget when output hits token limit, fails parse, or violates strong shape evidence.",
    )
    p.add_argument("--collect_logprobs", action="store_true")

    # Adaptive routing
    p.add_argument(
        "--routing_mode",
        choices=["speed", "quality", "exhaustive"],
        default="quality",
    )
    p.add_argument("--ultra_mode", choices=["never", "auto", "always"], default="auto")
    p.add_argument("--color_permutations", type=int, default=2)
    p.add_argument("--disable_deep", action="store_true")
    p.add_argument("--disable_d4", action="store_true")
    p.add_argument("--disable_color", action="store_true")
    p.add_argument("--disable_ultra", action="store_true")
    p.add_argument(
        "--disable_symbolic_candidates",
        action="store_true",
        help="Keep symbolic evidence for routers but exclude symbolic grids from final candidate ranking.",
    )

    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--score", action="store_true")
    return p.parse_args()


def resolve_default_submission_path(args) -> str:
    if args.submission_path:
        return args.submission_path
    if args.split == "test":
        return "/kaggle/working/submission.json"
    return f"/kaggle/working/submission_{args.split}.json"


def main():
    args = parse_args()
    random.seed(args.seed)

    # Force hidden runtime TEST before resolving any path/output name.
    if env_truthy("KAGGLE_IS_COMPETITION_RERUN"):
        args.split = "test"
        args.score = False
        args.challenge_path = None
        args.solution_path = None
        args.task_ids = None

    if args.split == "test" and args.task_ids:
        raise ValueError(
            "Partial --task_ids is forbidden for --split test because it would create an invalid Kaggle submission."
        )

    args.submission_path = resolve_default_submission_path(args)

    arc_deep_dir = discover_arc_deep(args.arc_deep_dir)
    router_root = discover_router_root(args.router_root)
    challenge_path, solution_path, sample_path = resolve_competition_paths(args)

    all_challenges = load_json(challenge_path)
    runtime_challenges = select_challenges(all_challenges, args.task_ids)
    runtime_fp = challenge_content_fingerprint(runtime_challenges)

    signature = {
        "pipeline_version": PIPELINE_VERSION,
        "split": args.split,
        "runtime_fingerprint": runtime_fp,
        "challenge": str(challenge_path),
        "router": str(router_root),
        "routing_mode": args.routing_mode,
        "ultra_mode": args.ultra_mode,
        "load_mode": args.load_mode,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "max_new_tokens_retry": args.max_new_tokens_retry,
        "color_permutations": args.color_permutations,
        "seed": args.seed,
        "disable_deep": args.disable_deep,
        "disable_d4": args.disable_d4,
        "disable_color": args.disable_color,
        "disable_ultra": args.disable_ultra,
        "disable_symbolic_candidates": args.disable_symbolic_candidates,
        "task_ids": parse_task_ids_csv(args.task_ids),
    }
    run_id = args.run_id or f"{args.split}_{runtime_fp}_{stable_hash(signature, 8)}"
    run_dir = Path(args.run_dir) if args.run_dir else Path(args.output_root) / f"run_{run_id}"

    if is_parent_process():
        # Critical: stale evaluation/public submission must never survive a
        # failed hidden-test rerun. Final file is recreated only after strict
        # merge validation passes.
        output_submission = Path(args.submission_path)
        if output_submission.exists():
            output_submission.unlink()
        building = output_submission.with_suffix(output_submission.suffix + ".building")
        if building.exists():
            building.unlink()

        if args.overwrite and run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        dump_json(run_dir / "config.json", signature, indent=2)

        preflight(args, arc_deep_dir, router_root, challenge_path)

        # Resolve once in parent; exact paths are passed to all workers.
        B, _, _ = import_arc_modules(arc_deep_dir)
        if args.model_path is None:
            args.model_path = str(B.find_base_model(Path(args.search_root)))
        if args.adapter_path is None:
            args.adapter_path = str(B.find_adapter([Path(args.search_root)]))
        print(f"[preflight] base model = {args.model_path}", flush=True)
        print(f"[preflight] adapter    = {args.adapter_path}", flush=True)
        print(f"[preflight] runtime fp = {runtime_fp}", flush=True)
        print(f"[preflight] output     = {args.submission_path}", flush=True)
        if args.sample_submission:
            print("[preflight] NOTE: --sample_submission ignored by V5 for safety", flush=True)

        launched = maybe_launch_torchrun(
            args,
            arc_deep_dir,
            router_root,
            challenge_path,
            run_dir,
        )
        if launched:
            merge_run(args, challenge_path, None, solution_path, run_dir)
            return

    run_dir.mkdir(parents=True, exist_ok=True)
    worker_main(args, arc_deep_dir, router_root, challenge_path, run_dir)
    if not is_parent_process():
        return
    merge_run(args, challenge_path, None, solution_path, run_dir)


if __name__ == "__main__":
    main()
