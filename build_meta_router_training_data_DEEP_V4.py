#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build V5 SAFE DEEP meta-router data from ConceptARC using frozen ARC QLoRA + comprehensive guided DSL program synthesis.

Designed for Kaggle with 4 x NVIDIA L4.

WHAT THIS SCRIPT DOES
---------------------
1) Auto-finds:
   - Qwen3-4B-Thinking-2507 base model
   - trained PEFT/QLoRA adapter (prefers final_adapter, else latest checkpoint)
   - ConceptARC official `corpus/`
2) Validates ConceptARC:
   - 16 concepts x 10 tasks = 160 tasks
   - official test examples have ground-truth outputs
3) Leakage-safe task split:
   default task_stratified = 6/2/2 tasks per concept
       train = 96 tasks
       dev   = 32 tasks
       test  = 32 tasks
   All queries/LOO instances from one original task stay in ONE split.
4) Creates router instances:
   - 3 official labeled test queries per task
   - optional Leave-One-Out (LOO) queries from demonstrations
5) For every instance, collects ONLY inference-time-available features:
   - static ARC structural features
   - FAST + DEEP COMPLETE typed-DSL symbolic program-synthesis evidence
   - QLoRA original + cheap D4 evidence
   - full D4 evidence
   - color-augmentation evidence
   - cross-solver agreement and runtime
6) Uses target ONLY to create labels:
   label_symbolic_correct
   label_qlora_original_correct
   label_qlora_cheap_correct
   label_d4_correct
   label_d4_gain
   label_color_correct
   label_color_gain_from_d4
   label_color_gain_after_previous
7) Exports:
   router_train.csv
   router_dev.csv
   router_test.csv
   router_all.csv
   router_audit.jsonl
   manifest.json

IMPORTANT
---------
- This does NOT train QLoRA again.
- QLoRA is frozen inference only.
- `concept` is metadata for analysis/splitting, NOT a hidden-test feature.
- target grids are NEVER included in the numeric feature columns.
- ARC-AGI-2 evaluation 120 is NOT read anywhere.

NORMAL KAGGLE RUN
-----------------
    python build_meta_router_training_data.py

The script auto-launches one independent inference worker per visible GPU.
It uses torchrun ONLY as a process launcher; no DDP/NCCL model synchronization
is used. Each L4 loads one 4-bit base + the same frozen QLoRA adapter.

SMOKE TEST
----------
    python build_meta_router_training_data.py --max_instances 16 --skip_color

FORCE PATHS
-----------
    python build_meta_router_training_data.py \
      --model_path /kaggle/input/.../qwen3-4b-thinking-2507 \
      --adapter_path /kaggle/input/.../final_adapter \
      --corpus_dir /kaggle/input/.../ConceptARC/corpus

RESUME
------
The collection is resumable per rank by default. Use --overwrite to rebuild.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# V4 DEEP symbolic/program-synthesis engine.
# SAME module must be imported by the final hidden ARC solver.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from arc_program_synthesis_DEEP_COMPLETE import (
    ARCDeepProgramSynthesisEngine,
    StageConfig as DeepSymbolicStageConfig,
    symbolic_result_to_features,
)

_DEEP_SYMBOLIC_ENGINE = ARCDeepProgramSynthesisEngine(
    stage_config={
        "fast": DeepSymbolicStageConfig(
            max_cost=int(os.environ.get("ARC_SYM_FAST_COST", "4")),
            beam_per_type=int(os.environ.get("ARC_SYM_FAST_BEAM", "220")),
            max_programs=int(os.environ.get("ARC_SYM_FAST_MAX_PROGRAMS", "12000")),
            runtime_s=float(os.environ.get("ARC_SYM_FAST_SECONDS", "2.0")),
            arg_pool=int(os.environ.get("ARC_SYM_FAST_ARG_POOL", "80")),
            per_primitive_expand=int(os.environ.get("ARC_SYM_FAST_EXPAND", "900")),
            family_quota=int(os.environ.get("ARC_SYM_FAST_FAMILY_QUOTA", "120")),
        ),
        "medium": DeepSymbolicStageConfig(
            max_cost=int(os.environ.get("ARC_SYM_MEDIUM_COST", "7")),
            beam_per_type=int(os.environ.get("ARC_SYM_MEDIUM_BEAM", "900")),
            max_programs=int(os.environ.get("ARC_SYM_MEDIUM_MAX_PROGRAMS", "100000")),
            runtime_s=float(os.environ.get("ARC_SYM_MEDIUM_SECONDS", "10.0")),
            arg_pool=int(os.environ.get("ARC_SYM_MEDIUM_ARG_POOL", "240")),
            per_primitive_expand=int(os.environ.get("ARC_SYM_MEDIUM_EXPAND", "3500")),
            family_quota=int(os.environ.get("ARC_SYM_MEDIUM_FAMILY_QUOTA", "450")),
        ),
        "deep": DeepSymbolicStageConfig(
            max_cost=int(os.environ.get("ARC_SYM_DEEP_COST", "10")),
            beam_per_type=int(os.environ.get("ARC_SYM_DEEP_BEAM", "3200")),
            max_programs=int(os.environ.get("ARC_SYM_DEEP_MAX_PROGRAMS", "450000")),
            runtime_s=float(os.environ.get("ARC_SYM_DEEP_SECONDS", "35.0")),
            arg_pool=int(os.environ.get("ARC_SYM_DEEP_ARG_POOL", "600")),
            per_primitive_expand=int(os.environ.get("ARC_SYM_DEEP_EXPAND", "9000")),
            family_quota=int(os.environ.get("ARC_SYM_DEEP_FAMILY_QUOTA", "1500")),
        ),
        "ultra": DeepSymbolicStageConfig(
            max_cost=int(os.environ.get("ARC_SYM_ULTRA_COST", "12")),
            beam_per_type=int(os.environ.get("ARC_SYM_ULTRA_BEAM", "6500")),
            max_programs=int(os.environ.get("ARC_SYM_ULTRA_MAX_PROGRAMS", "1200000")),
            runtime_s=float(os.environ.get("ARC_SYM_ULTRA_SECONDS", "90.0")),
            arg_pool=int(os.environ.get("ARC_SYM_ULTRA_ARG_POOL", "1100")),
            per_primitive_expand=int(os.environ.get("ARC_SYM_ULTRA_EXPAND", "18000")),
            family_quota=int(os.environ.get("ARC_SYM_ULTRA_FAMILY_QUOTA", "3000")),
        ),
    }
)


def advanced_symbolic_solve(demos, query, stage, loo_validate=False):
    return _DEEP_SYMBOLIC_ENGINE.solve(
        train_pairs=demos,
        test_input=query,
        stage=stage,
        qlora_guidance=None,
        loo_validate=loo_validate,
    )


def advanced_symbolic_features(result, prefix):
    out = symbolic_result_to_features(result, prefix=prefix)
    out[f"{prefix}_stage_ordinal"] = {
        "fast": 0.0,
        "medium": 1.0,
        "deep": 2.0,
        "ultra": 3.0,
    }.get(result.get("search_stage"), -1.0)
    return out

# Keep CPU/tokenizer behavior predictable on four workers.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ---------------------------------------------------------------------------
# Optional bitsandbytes detection.
#
# V4.2 does NOT require 4-bit loading.  On L4, Qwen3-4B can be loaded in
# BF16 per GPU when Kaggle ships an old/missing bitsandbytes package.
# ---------------------------------------------------------------------------
def _version_tuple(s: str):
    nums = []
    for part in re.findall(r"\d+", str(s))[:3]:
        nums.append(int(part))
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def bitsandbytes_status():
    try:
        from importlib.metadata import version as _pkg_version
        v = _pkg_version("bitsandbytes")
        ok = _version_tuple(v) >= (0, 46, 1)
        return {
            "installed": True,
            "version": v,
            "supports_transformers_4bit": bool(ok),
        }
    except Exception as e:
        return {
            "installed": False,
            "version": None,
            "supports_transformers_4bit": False,
            "error": repr(e),
        }


def _from_pretrained_dtype_compat(
    model_cls,
    model_path,
    model_dtype,
    **kwargs,
):
    """Load HF models across Kaggle/Transformers API variants.

    Current Kaggle Qwen3 stack accepts torch_dtype=... while dtype=... can be
    forwarded into Qwen3ForCausalLM.__init__, where it is invalid.
    """
    kwargs = dict(kwargs)

    try:
        return model_cls.from_pretrained(
            str(model_path),
            torch_dtype=model_dtype,
            **kwargs,
        )
    except TypeError as e:
        if "torch_dtype" not in str(e):
            raise

    return model_cls.from_pretrained(
        str(model_path),
        dtype=model_dtype,
        **kwargs,
    )


def resolve_model_load_mode(requested: str) -> str:
    """Resolve auto|4bit|bf16 into an executable load mode."""
    requested = str(requested).lower()
    if requested not in {"auto", "4bit", "bf16"}:
        raise ValueError(f"Unknown load_mode={requested}")

    if requested == "bf16":
        return "bf16"

    st = bitsandbytes_status()
    if requested == "4bit":
        if not st["supports_transformers_4bit"]:
            raise RuntimeError(
                "--load_mode 4bit requested, but Transformers 4-bit loading "
                "requires bitsandbytes>=0.46.1. "
                f"Detected bitsandbytes={st.get('version')!r}. "
                "Use --load_mode bf16 or install a compatible bitsandbytes."
            )
        return "4bit"

    # auto
    return "4bit" if st["supports_transformers_4bit"] else "bf16"


# ============================================================================
# CONSTANTS
# ============================================================================

DEFAULT_MODEL_PATH = "/kaggle/input/datasets/leminhhung0101/qwen3-4b-thinking-2507"
DEFAULT_OUTPUT_ROOT = "/kaggle/working/conceptarc_meta_router_data"

EXPECTED_CONCEPTS = [
    "AboveBelow",
    "Center",
    "CleanUp",
    "CompleteShape",
    "Copy",
    "Count",
    "ExtendToBoundary",
    "ExtractObjects",
    "FilledNotFilled",
    "HorizontalVertical",
    "InsideOutside",
    "MoveToBoundary",
    "Order",
    "SameDifferent",
    "TopBottom2D",
    "TopBottom3D",
]

EXPECTED_TASKS_PER_CONCEPT = 10
EXPECTED_TOTAL_TASKS = 160
EXPECTED_TESTS_PER_TASK = 3

# Cheap QLoRA probe = four views. Full D4 reuses these and adds the other four.
CHEAP_D4_OPS = [0, 1, 2, 4]  # identity, rot90, rot180, flip-H
FULL_D4_OPS = list(range(8))

D4_NAMES = {
    0: "identity",
    1: "rot90",
    2: "rot180",
    3: "rot270",
    4: "flip_h",
    5: "flip_v",
    6: "transpose",
    7: "anti_transpose",
}

# Complexity is deliberately simple/monotonic. It is evidence, not a theorem.
SYMBOLIC_COMPLEXITY = {
    "identity": 1,
    "rot90": 1,
    "rot180": 1,
    "rot270": 1,
    "flip_h": 1,
    "flip_v": 1,
    "transpose": 1,
    "anti_transpose": 1,
    "crop_nonzero": 2,
    "crop_rarest_color": 3,
    "crop_most_common_color": 3,
    "extract_largest_component": 3,
    "crop_largest_component_bbox": 3,
    "recolor_map": 3,
    "constant_output": 4,
}


# ============================================================================
# SMALL IO HELPERS
# ============================================================================

def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_parent_process() -> bool:
    return os.environ.get("LOCAL_RANK") is None


def log(*args, **kwargs) -> None:
    if rank() == 0:
        print(*args, **kwargs, flush=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def grid_key(grid: Optional[List[List[int]]]) -> Optional[Tuple[Tuple[int, ...], ...]]:
    if grid is None:
        return None
    return tuple(tuple(int(v) for v in row) for row in grid)


def exact_grid(a: Optional[List[List[int]]], b: Optional[List[List[int]]]) -> bool:
    return a is not None and b is not None and grid_key(a) == grid_key(b)


def grid_to_text(grid: List[List[int]]) -> str:
    return "\n".join("".join(str(int(v)) for v in row) for row in grid)


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


# ============================================================================
# PATH AUTO-DISCOVERY
# ============================================================================

def looks_like_conceptarc_corpus(path: Path) -> bool:
    """Lightweight corpus detector.

    We require all official concept directories, but do not reject a corpus
    just because one repository revision has a non-canonical task/demo count.
    Detailed validation happens in load_conceptarc().
    """
    if not path.is_dir():
        return False
    names = {p.name for p in path.iterdir() if p.is_dir()}
    if not set(EXPECTED_CONCEPTS).issubset(names):
        return False
    return all(
        any((path / c).glob("*.json"))
        for c in EXPECTED_CONCEPTS
    )


def find_conceptarc_corpus(search_root: Path) -> Path:
    candidates: List[Path] = []
    for p in search_root.rglob("corpus"):
        try:
            if looks_like_conceptarc_corpus(p):
                candidates.append(p)
        except OSError:
            pass
    if not candidates:
        raise FileNotFoundError(
            f"Could not find official ConceptARC corpus under {search_root}. "
            "Add ConceptARC as Kaggle Input or pass --corpus_dir."
        )
    candidates.sort(key=lambda p: (len(p.parts), str(p)))
    return candidates[0]


def looks_like_hf_model(path: Path) -> bool:
    if not (path / "config.json").exists():
        return False
    return (
        (path / "model.safetensors.index.json").exists()
        or bool(list(path.glob("model-*.safetensors")))
        or (path / "model.safetensors").exists()
    )


def find_base_model(search_root: Path) -> Path:
    preferred = Path(DEFAULT_MODEL_PATH)
    if preferred.exists() and looks_like_hf_model(preferred):
        return preferred

    candidates = []
    for cfg in search_root.rglob("config.json"):
        p = cfg.parent
        try:
            if looks_like_hf_model(p) and "qwen3" in str(p).lower():
                candidates.append(p)
        except OSError:
            pass
    if not candidates:
        raise FileNotFoundError(
            "Could not find Qwen base model. Pass --model_path explicitly."
        )
    candidates.sort(key=lambda p: ("thinking" not in str(p).lower(), len(p.parts), str(p)))
    return candidates[0]


def adapter_step(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)", path.name)
    return int(m.group(1)) if m else -1


def find_adapter(search_roots: Sequence[Path]) -> Path:
    candidates: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for cfg in root.rglob("adapter_config.json"):
            p = cfg.parent
            if (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists():
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            "No PEFT adapter found. Pass --adapter_path. "
            "Expected final_adapter/ or checkpoint-*/adapter_model.safetensors."
        )

    # Prefer final_adapter from this ARC project. Otherwise latest checkpoint.
    def score(p: Path):
        s = str(p).lower()
        final = 1 if p.name == "final_adapter" else 0
        arc = 1 if "arc" in s and "qwen" in s else 0
        step = adapter_step(p)
        return (final, arc, step, -len(p.parts), str(p))

    candidates.sort(key=score, reverse=True)
    return candidates[0]


# ============================================================================
# CONCEPTARC VALIDATION + SPLIT
# ============================================================================

def is_grid(grid: Any) -> bool:
    if not isinstance(grid, list) or not grid:
        return False
    if not all(isinstance(r, list) and len(r) > 0 for r in grid):
        return False
    w = len(grid[0])
    if any(len(r) != w for r in grid):
        return False
    if len(grid) > 30 or w > 30:
        return False
    return all(isinstance(v, int) and 0 <= v <= 9 for r in grid for v in r)


def validate_task(
    task: Dict[str, Any],
    task_id: str,
    strict_official_layout: bool = False,
) -> List[str]:
    """Validate a ConceptARC task and return non-fatal layout warnings.

    Important fix:
    some downloaded/repository revisions may contain a task whose number of
    train demonstrations differs from the README's nominal 1-4 range.
    That is not a reason to crash the whole 4-GPU collection job.  The actual
    requirements for this builder are simply:
      - >=1 labeled train pair,
      - >=1 labeled test pair,
      - valid ARC grids.

    Set --strict_official_layout only when you intentionally want to enforce
    the nominal README layout (1-4 demonstrations and 3 tests).
    """
    warnings: List[str] = []

    if "train" not in task or "test" not in task:
        raise ValueError(f"{task_id}: missing train/test")
    if not isinstance(task["train"], list) or not isinstance(task["test"], list):
        raise ValueError(f"{task_id}: train/test must be lists")
    if len(task["train"]) < 1:
        raise ValueError(f"{task_id}: expected at least 1 train demonstration")
    if len(task["test"]) < 1:
        raise ValueError(f"{task_id}: expected at least 1 labeled test example")

    if not (1 <= len(task["train"]) <= 4):
        msg = (
            f"{task_id}: non-canonical train demo count={len(task['train'])}; "
            "continuing because the task is still valid for router-data generation"
        )
        if strict_official_layout:
            raise ValueError(msg)
        warnings.append(msg)

    if len(task["test"]) != EXPECTED_TESTS_PER_TASK:
        msg = (
            f"{task_id}: non-canonical test count={len(task['test'])}; "
            f"README nominal count is {EXPECTED_TESTS_PER_TASK}; continuing"
        )
        if strict_official_layout:
            raise ValueError(msg)
        warnings.append(msg)

    for section in ("train", "test"):
        for i, p in enumerate(task[section]):
            if not isinstance(p, dict):
                raise ValueError(f"{task_id}/{section}/{i}: pair must be an object")
            if "input" not in p or "output" not in p:
                raise ValueError(f"{task_id}/{section}/{i}: missing input/output")
            if not is_grid(p["input"]) or not is_grid(p["output"]):
                raise ValueError(f"{task_id}/{section}/{i}: invalid ARC grid")

    return warnings


def load_conceptarc(
    corpus_dir: Path,
    strict_official_layout: bool = False,
) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    layout_warnings: List[str] = []

    for concept in EXPECTED_CONCEPTS:
        concept_dir = corpus_dir / concept
        if not concept_dir.is_dir():
            raise ValueError(f"Missing ConceptARC concept directory: {concept_dir}")

        files = sorted(concept_dir.glob("*.json"))
        if not files:
            raise ValueError(f"{concept}: no JSON tasks found")

        if len(files) != EXPECTED_TASKS_PER_CONCEPT:
            msg = (
                f"{concept}: found {len(files)} JSON tasks; "
                f"nominal ConceptARC count is {EXPECTED_TASKS_PER_CONCEPT}"
            )
            if strict_official_layout:
                raise ValueError(msg)
            layout_warnings.append(msg)

        for p in files:
            task = load_json(p)
            task_id = f"{concept}/{p.stem}"
            layout_warnings.extend(
                validate_task(
                    task,
                    task_id,
                    strict_official_layout=strict_official_layout,
                )
            )
            tasks.append(
                {
                    "task_id": task_id,
                    "concept": concept,
                    "source_path": str(p),
                    "train": task["train"],
                    "test": task["test"],
                }
            )

    if len(tasks) != EXPECTED_TOTAL_TASKS:
        msg = (
            f"Loaded {len(tasks)} tasks; nominal ConceptARC total is "
            f"{EXPECTED_TOTAL_TASKS}"
        )
        if strict_official_layout:
            raise ValueError(msg)
        layout_warnings.append(msg)

    if layout_warnings and rank() == 0:
        print("[ConceptARC] layout warnings (non-fatal):", flush=True)
        for msg in layout_warnings[:50]:
            print("  -", msg, flush=True)
        if len(layout_warnings) > 50:
            print(
                f"  ... {len(layout_warnings) - 50} additional warnings omitted",
                flush=True,
            )

    return tasks


def task_split_stratified(
    tasks: List[Dict[str, Any]], seed: int
) -> Dict[str, str]:
    """Task-level stratified split.

    For the canonical 10 tasks/concept this is exactly 6/2/2.
    For any non-canonical repository revision, use an approximately 60/20/20
    split while assigning every task exactly once.
    """
    rng = random.Random(seed)
    by_concept: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks:
        by_concept.setdefault(t["concept"], []).append(t)

    mapping: Dict[str, str] = {}
    for concept in EXPECTED_CONCEPTS:
        group = sorted(by_concept.get(concept, []), key=lambda x: x["task_id"])
        if not group:
            raise ValueError(f"No tasks loaded for concept {concept}")
        rng.shuffle(group)

        n = len(group)
        if n == 10:
            n_train, n_dev = 6, 2
        elif n >= 3:
            n_train = max(1, int(round(0.60 * n)))
            n_dev = max(1, int(round(0.20 * n)))
            if n_train + n_dev >= n:
                n_dev = 1
                n_train = max(1, n - 2)
        elif n == 2:
            n_train, n_dev = 1, 0
        else:
            n_train, n_dev = 1, 0

        for i, t in enumerate(group):
            if i < n_train:
                split = "train"
            elif i < n_train + n_dev:
                split = "dev"
            else:
                split = "test"
            mapping[t["task_id"]] = split

    return mapping


def task_split_concept_heldout(
    tasks: List[Dict[str, Any]], seed: int
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    rng = random.Random(seed)
    concepts = EXPECTED_CONCEPTS[:]
    rng.shuffle(concepts)
    cs = {
        "train": sorted(concepts[:12]),
        "dev": sorted(concepts[12:14]),
        "test": sorted(concepts[14:16]),
    }
    c_to_split = {c: s for s, arr in cs.items() for c in arr}
    mapping = {t["task_id"]: c_to_split[t["concept"]] for t in tasks}
    return mapping, cs


def build_instances(
    tasks: List[Dict[str, Any]],
    split_map: Dict[str, str],
    include_loo: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for task in sorted(tasks, key=lambda x: x["task_id"]):
        split = split_map[task["task_id"]]

        # Official ConceptARC labeled test queries.
        for i, q in enumerate(task["test"]):
            rows.append(
                {
                    "instance_id": f"{task['task_id']}::official_test_{i}",
                    "task_id": task["task_id"],
                    "concept": task["concept"],
                    "split": split,
                    "instance_type": "official_test",
                    "query_index": i,
                    "demonstrations": task["train"],
                    "query_input": q["input"],
                    "target": q["output"],
                }
            )

        # Leave-One-Out from demonstrations. Useful to expand router data while
        # preserving task-level split and avoiding cross-task leakage.
        if include_loo and len(task["train"]) >= 2:
            for i, held in enumerate(task["train"]):
                demos = [p for j, p in enumerate(task["train"]) if j != i]
                rows.append(
                    {
                        "instance_id": f"{task['task_id']}::loo_{i}",
                        "task_id": task["task_id"],
                        "concept": task["concept"],
                        "split": split,
                        "instance_type": "loo",
                        "query_index": i,
                        "demonstrations": demos,
                        "query_input": held["input"],
                        "target": held["output"],
                    }
                )

    return rows


# ============================================================================
# GRID / STATIC FEATURES
# ============================================================================

def color_counts(grid: List[List[int]]) -> Counter:
    return Counter(int(v) for row in grid for v in row)


def shannon_entropy_from_counts(counts: Counter) -> float:
    n = sum(counts.values())
    if n <= 0:
        return 0.0
    e = 0.0
    for c in counts.values():
        p = c / n
        if p > 0:
            e -= p * math.log(p + 1e-12)
    return e


def components_same_color(grid: List[List[int]], ignore_zero: bool = True):
    a = np.asarray(grid, dtype=np.int64)
    h, w = a.shape
    seen = np.zeros((h, w), dtype=bool)
    comps = []

    for r in range(h):
        for c in range(w):
            if seen[r, c]:
                continue
            color = int(a[r, c])
            if ignore_zero and color == 0:
                seen[r, c] = True
                continue

            q = deque([(r, c)])
            seen[r, c] = True
            cells = []

            while q:
                rr, cc = q.popleft()
                cells.append((rr, cc))
                for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    nr, nc = rr + dr, cc + dc
                    if (
                        0 <= nr < h and 0 <= nc < w
                        and not seen[nr, nc]
                        and int(a[nr, nc]) == color
                    ):
                        seen[nr, nc] = True
                        q.append((nr, nc))

            comps.append({"color": color, "cells": cells})

    return comps


def grid_summary(grid: List[List[int]]) -> Dict[str, float]:
    a = np.asarray(grid, dtype=np.int64)
    h, w = a.shape
    area = h * w
    counts = color_counts(grid)
    nonzero = int(np.count_nonzero(a))
    comps = components_same_color(grid, ignore_zero=True)
    comp_sizes = [len(c["cells"]) for c in comps]

    return {
        "h": float(h),
        "w": float(w),
        "area": float(area),
        "aspect": float(w / max(h, 1)),
        "nonzero_frac": float(nonzero / max(area, 1)),
        "n_colors": float(len(counts)),
        "n_nonzero_colors": float(len([k for k in counts if k != 0])),
        "color_entropy": float(shannon_entropy_from_counts(counts)),
        "n_components": float(len(comps)),
        "largest_component_frac": float(max(comp_sizes, default=0) / max(area, 1)),
        "h_symmetry": float(np.mean(a == np.fliplr(a))),
        "v_symmetry": float(np.mean(a == np.flipud(a))),
        "diag_symmetry": float(np.mean(a == a.T)) if h == w else 0.0,
    }


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def static_task_features(
    demos: List[Dict[str, Any]],
    query_input: List[List[int]],
) -> Dict[str, float]:
    feats: Dict[str, float] = {}
    feats["static_n_demos"] = float(len(demos))

    q = grid_summary(query_input)
    for k, v in q.items():
        feats[f"static_query_{k}"] = v

    in_summaries = [grid_summary(p["input"]) for p in demos]
    out_summaries = [grid_summary(p["output"]) for p in demos]

    for field in [
        "h", "w", "area", "aspect", "nonzero_frac", "n_colors",
        "n_nonzero_colors", "color_entropy", "n_components",
        "largest_component_frac", "h_symmetry", "v_symmetry", "diag_symmetry",
    ]:
        m, s = mean_std([x[field] for x in in_summaries])
        feats[f"static_demo_in_{field}_mean"] = m
        feats[f"static_demo_in_{field}_std"] = s
        m, s = mean_std([x[field] for x in out_summaries])
        feats[f"static_demo_out_{field}_mean"] = m
        feats[f"static_demo_out_{field}_std"] = s

    area_ratios = []
    same_shape = []
    color_delta = []
    component_delta = []
    new_colors = []
    removed_colors = []

    for p, si, so in zip(demos, in_summaries, out_summaries):
        area_ratios.append(so["area"] / max(si["area"], 1.0))
        same_shape.append(
            float(
                len(p["input"]) == len(p["output"])
                and len(p["input"][0]) == len(p["output"][0])
            )
        )
        color_delta.append(so["n_colors"] - si["n_colors"])
        component_delta.append(so["n_components"] - si["n_components"])

        ci = set(color_counts(p["input"]).keys())
        co = set(color_counts(p["output"]).keys())
        new_colors.append(float(len(co - ci)))
        removed_colors.append(float(len(ci - co)))

    for name, vals in [
        ("area_ratio", area_ratios),
        ("same_shape", same_shape),
        ("color_delta", color_delta),
        ("component_delta", component_delta),
        ("new_colors", new_colors),
        ("removed_colors", removed_colors),
    ]:
        m, s = mean_std(vals)
        feats[f"static_demo_{name}_mean"] = m
        feats[f"static_demo_{name}_std"] = s

    # How consistently demo output sizes follow demo input sizes.
    feats["static_output_shape_consistency"] = float(
        len({(len(p["output"]), len(p["output"][0])) for p in demos}) == 1
    )
    feats["static_input_shape_consistency"] = float(
        len({(len(p["input"]), len(p["input"][0])) for p in demos}) == 1
    )

    return feats


# ============================================================================
# D4 + COLOR TRANSFORMS
# ============================================================================

def d4_transform(grid: List[List[int]], op: int) -> List[List[int]]:
    a = np.asarray(grid, dtype=np.int64)

    if op == 0:
        b = a
    elif op == 1:
        b = np.rot90(a, 1)
    elif op == 2:
        b = np.rot90(a, 2)
    elif op == 3:
        b = np.rot90(a, 3)
    elif op == 4:
        b = np.fliplr(a)
    elif op == 5:
        b = np.flipud(a)
    elif op == 6:
        b = a.T
    elif op == 7:
        b = np.rot90(a.T, 2)
    else:
        raise ValueError(op)

    return np.ascontiguousarray(b).tolist()


def inverse_d4_op(op: int) -> int:
    return {0: 0, 1: 3, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 7: 7}[op]


def recolor_grid(grid: List[List[int]], cmap: Sequence[int]) -> List[List[int]]:
    a = np.asarray(grid, dtype=np.int64)
    lut = np.asarray(cmap, dtype=np.int64)
    return lut[a].tolist()


def invert_color_map(cmap: Sequence[int]) -> List[int]:
    inv = [0] * len(cmap)
    for old, new in enumerate(cmap):
        inv[int(new)] = int(old)
    return inv


def deterministic_color_maps(seed: int, n: int) -> List[List[int]]:
    """
    Match QLoRA training augmentation: keep 0 fixed, permute 1..9.
    """
    maps = []
    for i in range(n):
        rng = random.Random(seed + 1009 * (i + 1))
        nz = list(range(1, 10))
        shuffled = nz[:]
        rng.shuffle(shuffled)
        cmap = list(range(10))
        for old, new in zip(nz, shuffled):
            cmap[old] = new
        maps.append(cmap)
    return maps


# ============================================================================
# SYMBOLIC SOLVER
# ============================================================================

def bbox_of_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    rr, cc = np.where(mask)
    if len(rr) == 0:
        return None
    return int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max())


def crop_nonzero(grid):
    a = np.asarray(grid, dtype=np.int64)
    bb = bbox_of_mask(a != 0)
    if bb is None:
        return grid
    r0, r1, c0, c1 = bb
    return a[r0:r1+1, c0:c1+1].tolist()


def choose_nonzero_color(grid, mode: str) -> Optional[int]:
    counts = color_counts(grid)
    items = [(c, n) for c, n in counts.items() if c != 0]
    if not items:
        return None
    if mode == "rarest":
        items.sort(key=lambda x: (x[1], x[0]))
    elif mode == "most_common":
        items.sort(key=lambda x: (-x[1], x[0]))
    else:
        raise ValueError(mode)
    return int(items[0][0])


def crop_color(grid, mode: str):
    a = np.asarray(grid, dtype=np.int64)
    color = choose_nonzero_color(grid, mode)
    if color is None:
        return grid
    bb = bbox_of_mask(a == color)
    if bb is None:
        return grid
    r0, r1, c0, c1 = bb
    return a[r0:r1+1, c0:c1+1].tolist()


def largest_component(grid):
    comps = components_same_color(grid, ignore_zero=True)
    if not comps:
        return None
    comps = sorted(
        comps,
        key=lambda c: (-len(c["cells"]), c["color"], min(c["cells"])),
    )
    return comps[0]


def crop_largest_component_bbox(grid):
    a = np.asarray(grid, dtype=np.int64)
    comp = largest_component(grid)
    if comp is None:
        return grid
    rr = [x[0] for x in comp["cells"]]
    cc = [x[1] for x in comp["cells"]]
    r0, r1, c0, c1 = min(rr), max(rr), min(cc), max(cc)
    return a[r0:r1+1, c0:c1+1].tolist()


def extract_largest_component(grid):
    a = np.asarray(grid, dtype=np.int64)
    comp = largest_component(grid)
    if comp is None:
        return grid
    rr = [x[0] for x in comp["cells"]]
    cc = [x[1] for x in comp["cells"]]
    r0, r1, c0, c1 = min(rr), max(rr), min(cc), max(cc)
    out = np.zeros((r1-r0+1, c1-c0+1), dtype=np.int64)
    color = comp["color"]
    for r, c in comp["cells"]:
        out[r-r0, c-c0] = color
    return out.tolist()


def infer_recolor_map(demos: List[Dict[str, Any]]) -> Optional[Dict[int, int]]:
    mapping: Dict[int, int] = {}
    for p in demos:
        a = p["input"]
        b = p["output"]
        if len(a) != len(b) or len(a[0]) != len(b[0]):
            return None
        for ra, rb in zip(a, b):
            for x, y in zip(ra, rb):
                x, y = int(x), int(y)
                if x in mapping and mapping[x] != y:
                    return None
                mapping[x] = y
    return mapping if mapping else None


def apply_recolor_map(grid, mapping: Dict[int, int]):
    return [[mapping.get(int(v), int(v)) for v in row] for row in grid]


def all_demo_outputs_same(demos) -> Optional[List[List[int]]]:
    if not demos:
        return None
    first = demos[0]["output"]
    if all(exact_grid(first, p["output"]) for p in demos[1:]):
        return first
    return None


def symbolic_hypotheses(
    demos: List[Dict[str, Any]],
    query: List[List[int]],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Search a compact generic rule library. Only rules fitting ALL demonstrations
    exactly are treated as exact hypotheses.
    """
    t0 = time.time()

    simple_funcs = {
        "identity": lambda g: g,
        "rot90": lambda g: d4_transform(g, 1),
        "rot180": lambda g: d4_transform(g, 2),
        "rot270": lambda g: d4_transform(g, 3),
        "flip_h": lambda g: d4_transform(g, 4),
        "flip_v": lambda g: d4_transform(g, 5),
        "transpose": lambda g: d4_transform(g, 6),
        "anti_transpose": lambda g: d4_transform(g, 7),
        "crop_nonzero": crop_nonzero,
        "crop_rarest_color": lambda g: crop_color(g, "rarest"),
        "crop_most_common_color": lambda g: crop_color(g, "most_common"),
        "extract_largest_component": extract_largest_component,
        "crop_largest_component_bbox": crop_largest_component_bbox,
    }

    candidates: List[Dict[str, Any]] = []

    def test_rule(name: str, fn):
        ok = 0
        total = len(demos)
        try:
            for p in demos:
                pred = fn(p["input"])
                if exact_grid(pred, p["output"]):
                    ok += 1
            fit = ok / max(total, 1)
            if ok == total:
                qpred = fn(query)
                if is_grid(qpred):
                    candidates.append(
                        {
                            "rule": name,
                            "complexity": SYMBOLIC_COMPLEXITY[name],
                            "train_fit": fit,
                            "grid": qpred,
                        }
                    )
            return fit
        except Exception:
            return 0.0

    best_partial = 0.0
    for name, fn in simple_funcs.items():
        best_partial = max(best_partial, test_rule(name, fn))

    # Learned global recolor mapping.
    recolor_map = infer_recolor_map(demos)
    if recolor_map is not None:
        fn = lambda g: apply_recolor_map(g, recolor_map)
        best_partial = max(best_partial, test_rule("recolor_map", fn))

    # Constant output is valid evidence but deliberately high-complexity / weak.
    const = all_demo_outputs_same(demos)
    if const is not None:
        fn = lambda g, const=const: const
        best_partial = max(best_partial, test_rule("constant_output", fn))

    candidates.sort(key=lambda x: (x["complexity"], x["rule"]))

    keys = [grid_key(c["grid"]) for c in candidates]
    counts = Counter(keys)
    unique = len(counts)
    top_agree = max(counts.values(), default=0) / max(len(candidates), 1)

    complexities = sorted(c["complexity"] for c in candidates)
    best_c = float(complexities[0]) if complexities else 99.0
    second_c = float(complexities[1]) if len(complexities) >= 2 else 99.0
    margin = second_c - best_c if complexities else 0.0

    # Hypothesis output entropy.
    if counts:
        probs = np.asarray(list(counts.values()), dtype=np.float64)
        probs /= probs.sum()
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    else:
        entropy = 0.0

    evidence = {
        "symbolic_available": float(bool(candidates)),
        "symbolic_best_train_fit": float(1.0 if candidates else best_partial),
        "symbolic_exact_rules": float(len(candidates)),
        "symbolic_unique_outputs": float(unique),
        "symbolic_output_top_share": float(top_agree),
        "symbolic_hypothesis_entropy": float(entropy),
        "symbolic_best_complexity": best_c,
        "symbolic_second_complexity": second_c,
        "symbolic_complexity_margin": float(margin),
        "symbolic_runtime_s": float(time.time() - t0),
    }

    return candidates, evidence


def select_symbolic_candidate(candidates: List[Dict[str, Any]]) -> Optional[List[List[int]]]:
    if not candidates:
        return None

    # First choose minimum complexity; within it, majority output.
    best_complexity = min(c["complexity"] for c in candidates)
    pool = [c for c in candidates if c["complexity"] == best_complexity]
    counts = Counter(grid_key(c["grid"]) for c in pool)
    winner, _ = counts.most_common(1)[0]
    for c in pool:
        if grid_key(c["grid"]) == winner:
            return c["grid"]
    return pool[0]["grid"]


# ============================================================================
# QLORA INFERENCE
# ============================================================================

def parse_grid_from_text(text: str) -> Optional[List[List[int]]]:
    """V5-safe parser for compact, spaced, or bracket/JSON ARC grids."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    work = text.replace("<|im_end|>", "\n").replace("<|endoftext|>", "\n")

    def valid_local(g):
        return is_grid(g)

    # First try balanced [[...]] Python/JSON fragments.
    nested = []
    for m in list(re.finditer(r"\[\s*\[", work))[-12:]:
        s = m.start(); depth = 0; endpos = None
        for i in range(s, min(len(work), s + 10000)):
            ch = work[i]
            if ch == "[": depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    endpos = i + 1; break
        if endpos is None: continue
        frag = work[s:endpos]
        val = None
        try: val = ast.literal_eval(frag)
        except Exception:
            try: val = json.loads(frag)
            except Exception: pass
        if valid_local(val): nested.append(val)
    if nested:
        nested.sort(key=lambda g: (len(g) * len(g[0]), len(g), len(g[0])))
        return nested[-1]

    def parse_row(raw):
        s = raw.strip()
        if not s: return None
        s = re.sub(r"^```(?:json|python|text)?\s*", "", s, flags=re.I)
        s = re.sub(r"```\s*$", "", s).strip()
        s = re.sub(r"^(?:[-*+]\s+)", "", s).strip()
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            toks = re.findall(r"\d+", inner)
            if toks and all(len(x) == 1 for x in toks) and re.sub(r"[0-9,\s]", "", inner) == "":
                return [int(x) for x in toks]
            return None
        if re.fullmatch(r"[0-9]+", s):
            return [int(ch) for ch in s]
        if re.fullmatch(r"[0-9](?:[\s,]+[0-9])+", s):
            return [int(x) for x in re.findall(r"[0-9]", s)]
        return None

    blocks = []; current = []
    def flush():
        nonlocal current
        if current and len({len(r) for r in current}) == 1 and valid_local(current):
            blocks.append(current)
        current = []
    for raw in work.splitlines():
        row = parse_row(raw)
        if row is None:
            flush(); continue
        if current and len(row) != len(current[0]):
            flush()
        current.append(row)
    flush()
    if not blocks: return None
    blocks.sort(key=lambda g: (len(g) * len(g[0]), len(g), len(g[0])))
    return blocks[-1]

def build_messages(
    demos: List[Dict[str, Any]],
    query: List[List[int]],
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    for p in demos:
        messages.append({"role": "user", "content": grid_to_text(p["input"])})
        messages.append({"role": "assistant", "content": grid_to_text(p["output"])})
    messages.append({"role": "user", "content": grid_to_text(query)})
    return messages


class FrozenQLoRASolver:
    def __init__(
        self,
        model_path: Path,
        adapter_path: Path,
        gpu_index: int,
        attn_implementation: str,
        max_prompt_tokens: int,
        max_new_tokens: int,
        collect_logprobs: bool,
        load_mode: str = "auto",
    ):
        self.device = torch.device(f"cuda:{gpu_index}")
        torch.cuda.set_device(gpu_index)

        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_new_tokens = int(max_new_tokens)
        self.collect_logprobs = bool(collect_logprobs)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.requested_load_mode = str(load_mode)
        self.load_mode = resolve_model_load_mode(load_mode)

        # NVIDIA L4 supports BF16.  Keep FP16 as a conservative fallback for
        # another CUDA device that does not.
        model_dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )

        if self.load_mode == "4bit":
            print(
                f"[GPU {gpu_index}] model load mode=4bit NF4 "
                f"| bitsandbytes={bitsandbytes_status().get('version')}",
                flush=True,
            )
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=model_dtype,
            )
            try:
                base = _from_pretrained_dtype_compat(
                    AutoModelForCausalLM,
                    model_path,
                    model_dtype,
                    quantization_config=bnb,
                    device_map={"": gpu_index},
                    attn_implementation=attn_implementation,
                    local_files_only=True,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                )
            except (ImportError, RuntimeError) as e:
                if self.requested_load_mode != "auto":
                    raise
                # A package can report a compatible version but still fail
                # CUDA/runtime validation.  Auto mode remains robust.
                print(
                    f"[GPU {gpu_index}] 4-bit load failed: {e}\\n"
                    f"[GPU {gpu_index}] falling back to "
                    f"{str(model_dtype).replace('torch.', '').upper()}",
                    flush=True,
                )
                self.load_mode = "bf16"
                torch.cuda.empty_cache()
                base = _from_pretrained_dtype_compat(
                    AutoModelForCausalLM,
                    model_path,
                    model_dtype,
                    device_map={"": gpu_index},
                    attn_implementation=attn_implementation,
                    local_files_only=True,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                )
        else:
            print(
                f"[GPU {gpu_index}] model load mode="
                f"{str(model_dtype).replace('torch.', '').upper()} "
                "(bitsandbytes-free fallback)",
                flush=True,
            )
            base = _from_pretrained_dtype_compat(
                AutoModelForCausalLM,
                model_path,
                model_dtype,
                device_map={"": gpu_index},
                attn_implementation=attn_implementation,
                local_files_only=True,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
            )

        base.eval()

        self.model = PeftModel.from_pretrained(
            base,
            str(adapter_path),
            is_trainable=False,
        )
        self.model.eval()
        self.model.config.use_cache = True

    def _encode_messages(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        current = list(messages)

        # Drop oldest demo pair(s) before ever truncating raw token IDs.
        while True:
            ids = self.tokenizer.apply_chat_template(
                current,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if ids.shape[-1] <= self.max_prompt_tokens:
                return ids.to(self.device)

            # Keep at least one demo pair + final query when possible.
            if len(current) >= 5:
                current = current[2:]
                continue

            # Rare fallback: retain the latest prompt tokens.
            return ids[:, -self.max_prompt_tokens:].to(self.device)

    def generate(
        self,
        demos: List[Dict[str, Any]],
        query: List[List[int]],
    ) -> Dict[str, Any]:
        messages = build_messages(demos, query)
        input_ids = self._encode_messages(messages)
        prompt_len = int(input_ids.shape[-1])
        attention_mask = torch.ones_like(input_ids)

        kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_new_tokens,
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
            # One conservative retry after releasing cached allocator blocks.
            torch.cuda.empty_cache()
            input_ids = input_ids[:, -min(prompt_len, 4096):]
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

            # Mean selected-token log-probability.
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

        grid = parse_grid_from_text(text)

        eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple, set)) else [eos])
        last_id = int(generated[0, -1]) if generated.shape[-1] else -1
        finished_eos = last_id in eos_ids
        hit_token_limit = int(generated.shape[-1]) >= int(self.max_new_tokens) and not finished_eos
        if hit_token_limit:
            # Never turn a truncated rectangular prefix into router evidence.
            grid = None

        return {
            "grid": grid,
            "valid": bool(grid is not None and is_grid(grid)),
            "mean_logprob": mean_logprob,
            "runtime_s": float(runtime),
            "prompt_tokens": prompt_len,
            "generated_tokens": int(generated.shape[-1]),
            "finished_eos": bool(finished_eos),
            "hit_token_limit": bool(hit_token_limit),
            "text_tail": text[-2400:],
        }


def transformed_instance_d4(
    demos: List[Dict[str, Any]],
    query: List[List[int]],
    op: int,
):
    d = [
        {
            "input": d4_transform(p["input"], op),
            "output": d4_transform(p["output"], op),
        }
        for p in demos
    ]
    q = d4_transform(query, op)
    return d, q


def transformed_instance_color(
    demos: List[Dict[str, Any]],
    query: List[List[int]],
    cmap: Sequence[int],
):
    d = [
        {
            "input": recolor_grid(p["input"], cmap),
            "output": recolor_grid(p["output"], cmap),
        }
        for p in demos
    ]
    q = recolor_grid(query, cmap)
    return d, q


def run_d4_views(
    solver: FrozenQLoRASolver,
    demos,
    query,
    ops: Sequence[int],
) -> List[Dict[str, Any]]:
    views = []
    for op in ops:
        td, tq = transformed_instance_d4(demos, query, op)
        res = solver.generate(td, tq)
        pred = res["grid"]
        if pred is not None:
            try:
                pred = d4_transform(pred, inverse_d4_op(op))
            except Exception:
                pred = None
        views.append(
            {
                "name": D4_NAMES[op],
                "op": op,
                "grid": pred,
                "valid": bool(pred is not None and is_grid(pred)),
                "mean_logprob": res["mean_logprob"],
                "runtime_s": res["runtime_s"],
                "prompt_tokens": res["prompt_tokens"],
                "generated_tokens": res["generated_tokens"],
                "text_tail": res["text_tail"],
            }
        )
    return views


def run_color_views(
    solver: FrozenQLoRASolver,
    demos,
    query,
    maps: Sequence[Sequence[int]],
) -> List[Dict[str, Any]]:
    views = []
    for i, cmap in enumerate(maps):
        td, tq = transformed_instance_color(demos, query, cmap)
        res = solver.generate(td, tq)
        pred = res["grid"]
        if pred is not None:
            try:
                pred = recolor_grid(pred, invert_color_map(cmap))
            except Exception:
                pred = None
        views.append(
            {
                "name": f"color_{i}",
                "grid": pred,
                "valid": bool(pred is not None and is_grid(pred)),
                "mean_logprob": res["mean_logprob"],
                "runtime_s": res["runtime_s"],
                "prompt_tokens": res["prompt_tokens"],
                "generated_tokens": res["generated_tokens"],
                "text_tail": res["text_tail"],
            }
        )
    return views


def consensus_summary(
    views: Sequence[Dict[str, Any]],
    prefix: str,
) -> Tuple[Optional[List[List[int]]], Dict[str, float]]:
    valid = [v for v in views if v.get("valid") and v.get("grid") is not None]
    feats: Dict[str, float] = {}

    feats[f"{prefix}_n_views"] = float(len(views))
    feats[f"{prefix}_valid_rate"] = float(len(valid) / max(len(views), 1))

    if not valid:
        feats[f"{prefix}_unique_candidates"] = 0.0
        feats[f"{prefix}_top_share"] = 0.0
        feats[f"{prefix}_entropy"] = 0.0
        feats[f"{prefix}_mean_logprob"] = 0.0
        feats[f"{prefix}_runtime_s"] = float(sum(v.get("runtime_s", 0.0) for v in views))
        feats[f"{prefix}_mean_prompt_tokens"] = 0.0
        feats[f"{prefix}_mean_generated_tokens"] = 0.0
        return None, feats

    counts = Counter(grid_key(v["grid"]) for v in valid)
    # Stable winner: count, then average logprob among supporters.
    scored = []
    for k, count in counts.items():
        supporters = [v for v in valid if grid_key(v["grid"]) == k]
        mlp = float(np.mean([v.get("mean_logprob", 0.0) for v in supporters]))
        scored.append((count, mlp, k))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    winner_key = scored[0][2]
    winner = next(v["grid"] for v in valid if grid_key(v["grid"]) == winner_key)

    probs = np.asarray(list(counts.values()), dtype=np.float64)
    probs /= probs.sum()
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())

    feats[f"{prefix}_unique_candidates"] = float(len(counts))
    feats[f"{prefix}_top_share"] = float(max(counts.values()) / len(valid))
    feats[f"{prefix}_entropy"] = entropy
    feats[f"{prefix}_mean_logprob"] = float(
        np.mean([v.get("mean_logprob", 0.0) for v in valid])
    )
    feats[f"{prefix}_runtime_s"] = float(sum(v.get("runtime_s", 0.0) for v in views))
    feats[f"{prefix}_mean_prompt_tokens"] = float(
        np.mean([v.get("prompt_tokens", 0) for v in valid])
    )
    feats[f"{prefix}_mean_generated_tokens"] = float(
        np.mean([v.get("generated_tokens", 0) for v in valid])
    )

    return winner, feats


# ============================================================================
# PROCESS ONE ROUTER INSTANCE
# ============================================================================

def process_instance(
    instance: Dict[str, Any],
    solver: FrozenQLoRASolver,
    color_permutations: int,
    skip_color: bool,
    symbolic_deep_stage: str = "deep",
    symbolic_loo: bool = False,
    include_symbolic_ultra: bool = False,
) -> Dict[str, Any]:
    demos = instance["demonstrations"]
    query = instance["query_input"]
    target = instance["target"]

    total_start = time.time()

    # ------------------------
    # Static features
    # ------------------------
    features = static_task_features(demos, query)

    # ------------------------
    # Advanced Symbolic Program Synthesis
    # FAST = evidence available before expensive routing decisions.
    # DEEP = later-stage symbolic evidence.
    # Both use the SAME typed DSL engine that should be imported by final solver.
    # ------------------------
    symbolic_fast_result = advanced_symbolic_solve(
        demos, query, "fast", loo_validate=False
    )
    symbolic_deep_result = advanced_symbolic_solve(
        demos,
        query,
        symbolic_deep_stage,
        loo_validate=symbolic_loo,
    )

    features.update(
        advanced_symbolic_features(symbolic_fast_result, "symbolic_fast")
    )
    features.update(
        advanced_symbolic_features(symbolic_deep_result, "symbolic_deep")
    )

    symbolic_fast_pred = symbolic_fast_result.get("candidate")
    symbolic_deep_pred = symbolic_deep_result.get("candidate")

    symbolic_ultra_result = None
    symbolic_ultra_pred = None
    if include_symbolic_ultra and symbolic_deep_stage != "ultra":
        symbolic_ultra_result = advanced_symbolic_solve(
            demos,
            query,
            "ultra",
            loo_validate=symbolic_loo,
        )
        features.update(
            advanced_symbolic_features(symbolic_ultra_result, "symbolic_ultra")
        )
        symbolic_ultra_pred = symbolic_ultra_result.get("candidate")

    # Backward-compatible aliases use FAST evidence because this is what the
    # first-stage router is actually allowed to see.
    symbolic_pred = symbolic_fast_pred
    features["symbolic_available"] = features["symbolic_fast_available"]
    features["symbolic_best_train_fit"] = features["symbolic_fast_best_train_fit"]
    features["symbolic_exact_rules"] = features["symbolic_fast_exact_programs"]
    features["symbolic_unique_outputs"] = features["symbolic_fast_unique_outputs"]
    features["symbolic_output_top_share"] = features["symbolic_fast_output_top_share"]
    features["symbolic_hypothesis_entropy"] = features["symbolic_fast_hypothesis_entropy"]
    features["symbolic_best_complexity"] = features["symbolic_fast_best_complexity"]
    features["symbolic_second_complexity"] = features["symbolic_fast_second_complexity"]
    features["symbolic_complexity_margin"] = features["symbolic_fast_complexity_margin"]
    features["symbolic_runtime_s"] = features["symbolic_fast_runtime_s"]

    # ------------------------
    # QLoRA FULL D4 once
    # Cheap is a subset; no duplicated generations.
    # ------------------------
    d4_views = run_d4_views(solver, demos, query, FULL_D4_OPS)

    original_view = next(v for v in d4_views if v["op"] == 0)
    original_pred = original_view["grid"] if original_view["valid"] else None

    cheap_views = [v for v in d4_views if v["op"] in CHEAP_D4_OPS]
    cheap_pred, cheap_feats = consensus_summary(cheap_views, "qlora_cheap")
    d4_pred, d4_feats = consensus_summary(d4_views, "qlora_d4")
    features.update(cheap_feats)
    features.update(d4_feats)

    features["qlora_original_valid"] = float(original_pred is not None)
    features["qlora_original_logprob"] = float(original_view.get("mean_logprob", 0.0))
    features["qlora_original_runtime_s"] = float(original_view.get("runtime_s", 0.0))
    features["qlora_original_prompt_tokens"] = float(original_view.get("prompt_tokens", 0))
    features["qlora_original_generated_tokens"] = float(original_view.get("generated_tokens", 0))

    # Cross-solver agreements are target-free inference evidence.
    features["cross_symbolic_cheap_agree"] = float(
        symbolic_fast_pred is not None
        and cheap_pred is not None
        and exact_grid(symbolic_fast_pred, cheap_pred)
    )
    features["cross_symbolic_fast_cheap_agree"] = features["cross_symbolic_cheap_agree"]

    # D4 is a later-stage observation; deep symbolic may also be available here.
    features["cross_symbolic_d4_agree"] = float(
        symbolic_fast_pred is not None
        and d4_pred is not None
        and exact_grid(symbolic_fast_pred, d4_pred)
    )
    features["cross_symbolic_deep_d4_agree"] = float(
        symbolic_deep_pred is not None
        and d4_pred is not None
        and exact_grid(symbolic_deep_pred, d4_pred)
    )
    features["cross_symbolic_fast_deep_agree"] = float(
        symbolic_fast_pred is not None
        and symbolic_deep_pred is not None
        and exact_grid(symbolic_fast_pred, symbolic_deep_pred)
    )
    features["cross_symbolic_deep_ultra_agree"] = float(
        symbolic_deep_pred is not None
        and symbolic_ultra_pred is not None
        and exact_grid(symbolic_deep_pred, symbolic_ultra_pred)
    )
    features["cross_original_cheap_agree"] = float(
        original_pred is not None
        and cheap_pred is not None
        and exact_grid(original_pred, cheap_pred)
    )

    # ------------------------
    # Color stage
    # ------------------------
    color_views: List[Dict[str, Any]] = []
    color_pred = None
    if not skip_color and color_permutations > 0:
        cmap_seed = int(
            hashlib.sha256(instance["instance_id"].encode("utf-8")).hexdigest()[:12],
            16,
        )
        maps = deterministic_color_maps(cmap_seed, color_permutations)
        color_views = run_color_views(solver, demos, query, maps)
        color_pred, color_feats = consensus_summary(color_views, "qlora_color")
    else:
        color_feats = {
            "qlora_color_n_views": 0.0,
            "qlora_color_valid_rate": 0.0,
            "qlora_color_unique_candidates": 0.0,
            "qlora_color_top_share": 0.0,
            "qlora_color_entropy": 0.0,
            "qlora_color_mean_logprob": 0.0,
            "qlora_color_runtime_s": 0.0,
            "qlora_color_mean_prompt_tokens": 0.0,
            "qlora_color_mean_generated_tokens": 0.0,
        }
    features.update(color_feats)

    features["cross_d4_color_agree"] = float(
        d4_pred is not None
        and color_pred is not None
        and exact_grid(d4_pred, color_pred)
    )
    features["cross_symbolic_color_agree"] = float(
        symbolic_fast_pred is not None
        and color_pred is not None
        and exact_grid(symbolic_fast_pred, color_pred)
    )
    features["cross_symbolic_deep_color_agree"] = float(
        symbolic_deep_pred is not None
        and color_pred is not None
        and exact_grid(symbolic_deep_pred, color_pred)
    )

    # ------------------------
    # LABELS — target used ONLY here
    # ------------------------
    sym_fast_ok = exact_grid(symbolic_fast_pred, target)
    sym_deep_ok = exact_grid(symbolic_deep_pred, target)
    sym_ultra_ok = (
        exact_grid(symbolic_ultra_pred, target)
        if symbolic_ultra_pred is not None else False
    )
    orig_ok = exact_grid(original_pred, target)
    cheap_ok = exact_grid(cheap_pred, target)
    d4_ok = exact_grid(d4_pred, target)
    color_ok = exact_grid(color_pred, target)

    labels = {
        # Compatibility alias + explicit FAST/DEEP labels.
        "label_symbolic_correct": int(sym_fast_ok),
        "label_symbolic_fast_correct": int(sym_fast_ok),
        "label_symbolic_deep_correct": int(sym_deep_ok),
        "label_symbolic_deep_gain": int(sym_deep_ok and not sym_fast_ok),
        "label_symbolic_ultra_correct": int(sym_ultra_ok),
        "label_symbolic_ultra_gain": int(
            sym_ultra_ok and not (sym_fast_ok or sym_deep_ok)
        ),
        "label_qlora_original_correct": int(orig_ok),
        "label_qlora_cheap_correct": int(cheap_ok),
        "label_d4_correct": int(d4_ok),
        # Does full D4 improve over cheap QLoRA?
        "label_d4_gain": int(d4_ok and not cheap_ok),
        "label_color_correct": int(color_ok),
        # Useful if Color is considered after D4.
        "label_color_gain_from_d4": int(color_ok and not d4_ok),
        # Useful in the actual hybrid cascade after Symbolic + D4.
        "label_color_gain_after_previous": int(
            color_ok and not (sym_fast_ok or sym_deep_ok or sym_ultra_ok or d4_ok)
        ),
    }

    # Optional diagnostic labels that are still target-derived and must never
    # be used as features.
    labels["label_any_d4_view_correct"] = int(
        any(exact_grid(v["grid"], target) for v in d4_views if v["valid"])
    )
    labels["label_any_color_view_correct"] = int(
        any(exact_grid(v["grid"], target) for v in color_views if v["valid"])
    )

    features["runtime_total_s"] = float(time.time() - total_start)

    return {
        "instance_id": instance["instance_id"],
        "task_id": instance["task_id"],
        "concept": instance["concept"],  # metadata only
        "split": instance["split"],
        "instance_type": instance["instance_type"],
        "query_index": instance["query_index"],
        "features": features,
        "labels": labels,
        "audit": {
            "query_input": query,
            "target": target,
            "symbolic_candidate": symbolic_fast_pred,
            "symbolic_fast_candidate": symbolic_fast_pred,
            "symbolic_deep_candidate": symbolic_deep_pred,
            "symbolic_ultra_candidate": symbolic_ultra_pred,
            "symbolic_fast_programs": symbolic_fast_result.get("candidate_programs", []),
            "symbolic_deep_programs": symbolic_deep_result.get("candidate_programs", []),
            "symbolic_ultra_programs": (
                symbolic_ultra_result.get("candidate_programs", [])
                if symbolic_ultra_result is not None else []
            ),
            "symbolic_fast_exact_programs": symbolic_fast_result.get("exact_programs", []),
            "symbolic_deep_exact_programs": symbolic_deep_result.get("exact_programs", []),
            "symbolic_ultra_exact_programs": (
                symbolic_ultra_result.get("exact_programs", [])
                if symbolic_ultra_result is not None else []
            ),
            "qlora_original_candidate": original_pred,
            "qlora_cheap_candidate": cheap_pred,
            "qlora_d4_candidate": d4_pred,
            "qlora_color_candidate": color_pred,
            "d4_views": d4_views,
            "color_views": color_views,
        },
    }


# ============================================================================
# FLATTEN + EXPORT
# ============================================================================

METADATA_COLUMNS = [
    "instance_id",
    "task_id",
    "concept",
    "split",
    "instance_type",
    "query_index",
]


def flatten_router_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    row = {k: rec[k] for k in METADATA_COLUMNS}
    for k, v in rec["features"].items():
        row[f"feature_{k}"] = safe_float(v)
    for k, v in rec["labels"].items():
        row[k] = int(v)
    return row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    # Stable column order: metadata, features alphabetically, labels alphabetically.
    all_keys = set().union(*(r.keys() for r in rows))
    features = sorted(k for k in all_keys if k.startswith("feature_"))
    labels = sorted(k for k in all_keys if k.startswith("label_"))
    extras = sorted(all_keys - set(METADATA_COLUMNS) - set(features) - set(labels))
    fieldnames = METADATA_COLUMNS + extras + features + labels

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)



def conceptarc_preflight(
    corpus_dir: Path,
    strict_official_layout: bool = False,
) -> Dict[str, Any]:
    """CPU-only preflight so obvious corpus errors fail once before torchrun."""
    tasks = load_conceptarc(
        corpus_dir,
        strict_official_layout=strict_official_layout,
    )
    train_counts = [len(t["train"]) for t in tasks]
    test_counts = [len(t["test"]) for t in tasks]
    summary = {
        "corpus_dir": str(corpus_dir),
        "tasks": len(tasks),
        "train_min": min(train_counts),
        "train_max": max(train_counts),
        "test_min": min(test_counts),
        "test_max": max(test_counts),
    }
    return summary


# ============================================================================
# MULTI-GPU PROCESS LAUNCHER
# ============================================================================

def maybe_auto_launch(args) -> bool:
    if not is_parent_process():
        return False
    if args.no_auto_torchrun:
        return False

    n_cuda = torch.cuda.device_count()
    if n_cuda <= 1:
        return False

    nproc = min(args.num_gpus, n_cuda)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(nproc),
        str(Path(__file__).resolve()),
    ]
    forwarded = [x for x in sys.argv[1:] if x != "--no_auto_torchrun"]
    cmd += forwarded + ["--no_auto_torchrun"]

    try:
        import shlex
        rendered_cmd = shlex.join(cmd)
    except Exception:
        rendered_cmd = " ".join(cmd)

    print(
        f"[launcher] {n_cuda} CUDA GPUs detected -> "
        f"{nproc} independent QLoRA inference workers",
        flush=True,
    )
    print("[launcher]", rendered_cmd, flush=True)
    subprocess.run(cmd, check=True)
    return True


# ============================================================================
# CONFIG / SIGNATURE
# ============================================================================

def run_signature_dict(args, model_path, adapter_path, corpus_dir) -> Dict[str, Any]:
    return {
        "model_path": str(model_path),
        "adapter_path": str(adapter_path),
        "corpus_dir": str(corpus_dir),
        "seed": args.seed,
        "split_scheme": args.split_scheme,
        "include_loo": args.include_loo,
        "color_permutations": args.color_permutations,
        "skip_color": args.skip_color,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "collect_logprobs": args.collect_logprobs,
        "attn_implementation": args.attn_implementation,
        "load_mode": args.load_mode,
        "resolved_load_mode": resolve_model_load_mode(args.load_mode),
        "bitsandbytes_status": bitsandbytes_status(),
        "max_instances": args.max_instances,
        "symbolic_deep_stage": args.symbolic_deep_stage,
        "symbolic_loo": args.symbolic_loo,
        "include_symbolic_ultra": args.include_symbolic_ultra,
        "symbolic_engine_version": "V4.4_DEEP_TRANSFORMERS_COMPAT",
        "strict_official_layout": args.strict_official_layout,
    }


def signature_hash(obj: Dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--adapter_path", type=str, default=None)
    p.add_argument("--corpus_dir", type=str, default=None)
    p.add_argument("--search_root", type=str, default="/kaggle/input")
    p.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)

    p.add_argument("--seed", type=int, default=2023)
    p.add_argument(
        "--split_scheme",
        choices=["task_stratified", "concept_heldout"],
        default="task_stratified",
    )

    p.set_defaults(include_loo=True)
    p.add_argument(
        "--include_loo",
        dest="include_loo",
        action="store_true",
        help="Add Leave-One-Out instances from demonstrations (default).",
    )
    p.add_argument(
        "--no_loo",
        dest="include_loo",
        action="store_false",
    )

    p.add_argument("--color_permutations", type=int, default=2)
    p.add_argument("--skip_color", action="store_true")

    p.add_argument("--max_prompt_tokens", type=int, default=7168)
    p.add_argument("--max_new_tokens", type=int, default=3072)
    p.add_argument("--collect_logprobs", action="store_true")
    p.add_argument(
        "--attn_implementation",
        choices=["sdpa", "eager"],
        default="sdpa",
    )

    p.add_argument(
        "--load_mode",
        choices=["auto", "4bit", "bf16"],
        default="auto",
        help=(
            "QLoRA base-model load mode. auto=use NF4 when "
            "bitsandbytes>=0.46.1 is usable, otherwise BF16. "
            "bf16 avoids any bitsandbytes dependency."
        ),
    )

    p.add_argument("--num_gpus", type=int, default=4)
    p.add_argument("--no_auto_torchrun", action="store_true")

    p.add_argument(
        "--symbolic_deep_stage",
        choices=["deep", "ultra"],
        default="deep",
        help="Budget used for the symbolic_deep evidence stage.",
    )
    p.add_argument(
        "--symbolic_loo",
        action="store_true",
        help="Run expensive LOO symbolic validation for deep/ultra evidence.",
    )
    p.add_argument(
        "--include_symbolic_ultra",
        action="store_true",
        help="Collect a separate symbolic_ultra stage in addition to symbolic_deep.",
    )

    p.add_argument(
        "--strict_official_layout",
        action="store_true",
        help=(
            "Require nominal ConceptARC README counts exactly. "
            "Default is robust mode: valid labeled tasks are accepted even "
            "when demo/test counts are non-canonical."
        ),
    )

    p.add_argument(
        "--max_instances",
        type=int,
        default=0,
        help="0 = all. Use e.g. 16 for smoke testing.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete this rank's previous partial shard and rebuild.",
    )

    return p.parse_args()


# ============================================================================
# MAIN
# ============================================================================

def main():
    args = parse_args()

    # CPU-only corpus preflight in the parent process.  This prevents four
    # identical worker tracebacks for a malformed/non-canonical corpus.
    if is_parent_process():
        search_root_pre = Path(args.search_root)
        corpus_pre = (
            Path(args.corpus_dir)
            if args.corpus_dir
            else find_conceptarc_corpus(search_root_pre)
        )
        if not looks_like_conceptarc_corpus(corpus_pre):
            raise ValueError(f"Invalid ConceptARC corpus: {corpus_pre}")
        summary = conceptarc_preflight(
            corpus_pre,
            strict_official_layout=args.strict_official_layout,
        )
        print(
            "[preflight] ConceptARC OK | "
            f"tasks={summary['tasks']} | "
            f"train demos={summary['train_min']}..{summary['train_max']} | "
            f"test examples={summary['test_min']}..{summary['test_max']} | "
            f"path={summary['corpus_dir']}",
            flush=True,
        )

        bnb_st = bitsandbytes_status()
        resolved_load_mode = resolve_model_load_mode(args.load_mode)
        print(
            "[preflight] model loading | "
            f"requested={args.load_mode} | resolved={resolved_load_mode} | "
            f"bitsandbytes={bnb_st.get('version')} | "
            f"bnb_4bit_ok={bnb_st.get('supports_transformers_4bit')}",
            flush=True,
        )

    # Parent launches independent GPU workers only after preflight succeeds.
    if maybe_auto_launch(args):
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA evidence collection.")

    lr = local_rank()
    rk = rank()
    ws = world_size()
    torch.cuda.set_device(lr)

    search_root = Path(args.search_root)

    model_path = Path(args.model_path) if args.model_path else find_base_model(search_root)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if args.adapter_path:
        adapter_path = Path(args.adapter_path)
    else:
        adapter_path = find_adapter(
            [Path("/kaggle/working"), Path("/kaggle/input")]
        )
    if not adapter_path.exists():
        raise FileNotFoundError(adapter_path)

    corpus_dir = (
        Path(args.corpus_dir)
        if args.corpus_dir
        else find_conceptarc_corpus(search_root)
    )
    if not looks_like_conceptarc_corpus(corpus_dir):
        raise ValueError(f"Invalid ConceptARC corpus: {corpus_dir}")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    sig_obj = run_signature_dict(args, model_path, adapter_path, corpus_dir)
    sig = signature_hash(sig_obj)
    run_dir = output_root / f"run_{sig}"
    shard_dir = run_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Save immutable run signature. Rank 0 only.
    if rk == 0:
        dump_json(run_dir / "run_signature.json", sig_obj)

    # Load + split ConceptARC.
    tasks = load_conceptarc(
        corpus_dir,
        strict_official_layout=args.strict_official_layout,
    )
    heldout_concepts = None
    if args.split_scheme == "task_stratified":
        split_map = task_split_stratified(tasks, args.seed)
    else:
        split_map, heldout_concepts = task_split_concept_heldout(tasks, args.seed)

    instances = build_instances(tasks, split_map, include_loo=args.include_loo)

    # Stable global order before sharding.
    instances.sort(key=lambda x: (x["split"], x["task_id"], x["instance_id"]))

    if args.max_instances > 0:
        instances = instances[: args.max_instances]

    my_instances = [x for i, x in enumerate(instances) if i % ws == rk]

    shard_path = shard_dir / f"rank_{rk:02d}_of_{ws:02d}.jsonl"
    done_path = shard_dir / f"rank_{rk:02d}_of_{ws:02d}.done"

    if args.overwrite:
        if shard_path.exists():
            shard_path.unlink()
        if done_path.exists():
            done_path.unlink()

    existing = read_jsonl(shard_path)
    processed_ids = {r["instance_id"] for r in existing}

    print(
        f"[rank {rk}] GPU={torch.cuda.get_device_name(lr)} | "
        f"assigned={len(my_instances)} | already_done={len(processed_ids)}",
        flush=True,
    )

    # If the rank is already complete, do not reload the 4B model.
    remaining = [x for x in my_instances if x["instance_id"] not in processed_ids]

    if remaining:
        print(f"[rank {rk}] loading frozen QLoRA:", flush=True)
        print(f"[rank {rk}]   base    = {model_path}", flush=True)
        print(f"[rank {rk}]   adapter = {adapter_path}", flush=True)

        solver = FrozenQLoRASolver(
            model_path=model_path,
            adapter_path=adapter_path,
            gpu_index=lr,
            attn_implementation=args.attn_implementation,
            max_prompt_tokens=args.max_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            collect_logprobs=args.collect_logprobs,
            load_mode=args.load_mode,
        )

        t0 = time.time()
        for j, instance in enumerate(remaining, 1):
            rec = process_instance(
                instance,
                solver=solver,
                color_permutations=args.color_permutations,
                skip_color=args.skip_color,
                symbolic_deep_stage=args.symbolic_deep_stage,
                symbolic_loo=args.symbolic_loo,
                include_symbolic_ultra=args.include_symbolic_ultra,
            )
            append_jsonl(shard_path, rec)

            elapsed = time.time() - t0
            rate = j / max(elapsed, 1e-9)
            eta = (len(remaining) - j) / max(rate, 1e-9)
            print(
                f"[rank {rk}] {j}/{len(remaining)} "
                f"{instance['instance_id']} | "
                f"{rec['features']['runtime_total_s']:.1f}s | "
                f"ETA {eta/60:.1f}m",
                flush=True,
            )

    done_path.write_text("done\n", encoding="utf-8")

    # Rank 0 waits for all independent workers, then merges.
    if rk != 0:
        return

    print("[rank 0] waiting for all shard workers...", flush=True)
    deadline = time.time() + 48 * 3600
    expected_done = [
        shard_dir / f"rank_{r:02d}_of_{ws:02d}.done"
        for r in range(ws)
    ]

    while time.time() < deadline:
        if all(p.exists() for p in expected_done):
            break
        time.sleep(2.0)
    else:
        raise TimeoutError("Timed out waiting for router-data shards.")

    all_records: List[Dict[str, Any]] = []
    for r in range(ws):
        p = shard_dir / f"rank_{r:02d}_of_{ws:02d}.jsonl"
        all_records.extend(read_jsonl(p))

    # Dedup and restore global order.
    by_id = {r["instance_id"]: r for r in all_records}
    all_records = list(by_id.values())
    split_order = {"train": 0, "dev": 1, "test": 2}
    all_records.sort(
        key=lambda r: (
            split_order.get(r["split"], 9),
            r["task_id"],
            r["instance_id"],
        )
    )

    flat = [flatten_router_row(r) for r in all_records]

    write_csv(run_dir / "router_all.csv", flat)
    for split in ("train", "dev", "test"):
        write_csv(
            run_dir / f"router_{split}.csv",
            [r for r in flat if r["split"] == split],
        )

    # Unified audit file keeps candidate grids/text tails for debugging.
    audit_path = run_dir / "router_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    task_counts = Counter(split_map.values())
    instance_counts = Counter(r["split"] for r in all_records)
    type_counts = Counter(r["instance_type"] for r in all_records)

    # Label prevalence is useful because gain labels may be imbalanced.
    label_names = sorted(
        {k for r in all_records for k in r["labels"].keys()}
    )
    prevalence = {}
    for label in label_names:
        vals = [int(r["labels"].get(label, 0)) for r in all_records]
        prevalence[label] = {
            "positive": int(sum(vals)),
            "total": len(vals),
            "rate": float(sum(vals) / max(len(vals), 1)),
        }

    manifest = {
        "dataset": "ConceptARC 2023 -> meta-router evidence dataset",
        "run_signature": sig,
        "model_path": str(model_path),
        "adapter_path": str(adapter_path),
        "corpus_dir": str(corpus_dir),
        "world_size": ws,
        "split_scheme": args.split_scheme,
        "seed": args.seed,
        "include_loo": args.include_loo,
        "symbolic_deep_stage": args.symbolic_deep_stage,
        "symbolic_loo": args.symbolic_loo,
        "include_symbolic_ultra": args.include_symbolic_ultra,
        "strict_official_layout": args.strict_official_layout,
        "task_counts": dict(task_counts),
        "instance_counts": dict(instance_counts),
        "instance_type_counts": dict(type_counts),
        "total_records": len(all_records),
        "color_permutations": args.color_permutations,
        "skip_color": args.skip_color,
        "cheap_d4_ops": [D4_NAMES[x] for x in CHEAP_D4_OPS],
        "full_d4_ops": [D4_NAMES[x] for x in FULL_D4_OPS],
        "collect_logprobs": args.collect_logprobs,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "attn_implementation": args.attn_implementation,
        "heldout_concepts": heldout_concepts,
        "label_prevalence": prevalence,
        "leakage_guards": {
            "task_level_split": True,
            "all_queries_from_same_task_stay_together": True,
            "target_not_in_feature_columns": True,
            "concept_is_metadata_not_recommended_router_feature": True,
            "arc_agi_2_eval_120_not_loaded": True,
        },
        "recommended_files": {
            "train": str(run_dir / "router_train.csv"),
            "dev": str(run_dir / "router_dev.csv"),
            "test": str(run_dir / "router_test.csv"),
            "audit": str(audit_path),
        },
    }
    dump_json(run_dir / "manifest.json", manifest)

    print()
    print("=" * 80)
    print("META-ROUTER TRAINING DATA COMPLETE")
    print("=" * 80)
    print("run_dir :", run_dir)
    print("tasks   :", dict(task_counts))
    print("rows    :", dict(instance_counts))
    print("types   :", dict(type_counts))
    print()
    print("TRAIN :", run_dir / "router_train.csv")
    print("DEV   :", run_dir / "router_dev.csv")
    print("TEST  :", run_dir / "router_test.csv")
    print("AUDIT :", audit_path)
    print()
    print("IMPORTANT:")
    print("- Use columns beginning with feature_ as router inputs.")
    print("- Do NOT use concept/task_id/instance_id as model features.")
    print("- label_* columns are supervision targets only.")
    print("- ARC-AGI-2 evaluation 120 remains locked.")
    print("=" * 80)


if __name__ == "__main__":
    main()
