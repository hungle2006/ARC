#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FAST ARC QLoRA RESUME trainer for Qwen3-4B-Thinking-2507 on Kaggle L4 x4.

This version is designed for the case where an earlier Kaggle run was saved
as a Dataset/Input containing:
  - arc_qlora_dataset/
  - arc_qlora_token_cache/<cache-key>/
  - arc_qwen3_4b_thinking_.../checkpoint-XXXX/
  - this training script

It automatically:
  1) finds the ARC dataset under /kaggle/input,
  2) reuses the PREBUILT read-only token cache directly from /kaggle/input,
  3) finds the highest checkpoint step in both /kaggle/input and /kaggle/working,
  4) resumes training from that checkpoint,
  5) writes NEW checkpoints/final_adapter only to /kaggle/working.

The Qwen base model is still loaded from its Kaggle model/dataset input.

Preferred MODEL:
    /kaggle/input/datasets/leminhhung0101/qwen3-4b-thinking-2507

Expected data tree:
  arc_qlora_dataset/
  â”œâ”€â”€ train/
  â”‚   â”œâ”€â”€ arc2024_training/
  â”‚   â”‚   â”œâ”€â”€ challenges.json
  â”‚   â”‚   â””â”€â”€ solutions.json
  â”‚   â”œâ”€â”€ arc2024_eval_as_train/
  â”‚   â”‚   â”œâ”€â”€ challenges.json
  â”‚   â”‚   â””â”€â”€ solutions.json
  â”‚   â”œâ”€â”€ neurogolf_arcgen/
  â”‚   â”‚   â””â”€â”€ arc_gen_families.jsonl
  â”‚   â””â”€â”€ arc_agi_2_training/
  â”‚       â”œâ”€â”€ challenges.json
  â”‚       â””â”€â”€ solutions.json
  â””â”€â”€ benchmark/
      â””â”€â”€ arc_agi_2_evaluation/
          â”œâ”€â”€ challenges.json
          â””â”€â”€ solutions.json

IMPORTANT:
  benchmark/ is NEVER loaded into the training dataset.

Run directly from Kaggle Input:
  python /kaggle/input/.../train_arc_qlora_l4x4_RESUME_INPUT.py

No path arguments are required when the expected assets can be auto-discovered.

The script automatically relaunches itself with 4 distributed GPU processes.
You can also launch explicitly:
  torchrun --standalone --nproc_per_node=4 /kaggle/input/.../train_arc_qlora_l4x4_RESUME_INPUT.py --no_auto_torchrun
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Keep tokenizers from spawning many extra CPU threads per DDP rank.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.utils.data import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)


# ============================================================
# DEFAULT CONFIG
# ============================================================

DEFAULT_MODEL_PATH = (
    "/kaggle/input/datasets/leminhhung0101/qwen3-4b-thinking-2507"
)

# "auto" lets the script find the copied ARC dataset inside any attached
# Kaggle Input Dataset. This is important after saving a previous run as Input.
DEFAULT_DATA_ROOT = "auto"

# NEW writes must go to /kaggle/working because /kaggle/input is read-only.
DEFAULT_OUTPUT_DIR = (
    "/kaggle/working/arc_qwen3_4b_thinking_2507_qlora_resume"
)

# V1 dataset size: 85K few-shot ARC episodes.
DEFAULT_EPISODES = {
    "arc2024_training": 10_000,
    "arc2024_eval_as_train": 10_000,
    "arc_agi_2_training": 25_000,
    "neurogolf_arcgen": 40_000,
}



# ============================================================
# KAGGLE INPUT / RESUME ASSET DISCOVERY
# ============================================================

KAGGLE_INPUT_ROOT = Path("/kaggle/input")


def _checkpoint_step(path: Path) -> int:
    """Return N from checkpoint-N, or -1 for a non-checkpoint path."""
    try:
        return int(path.name.rsplit("-", 1)[-1])
    except Exception:
        return -1


def _checkpoint_is_resumable(path: Path) -> bool:
    """Require Trainer/optimizer state plus PEFT adapter weights."""
    if not path.is_dir() or _checkpoint_step(path) < 0:
        return False

    core = [
        path / "trainer_state.json",
        path / "optimizer.pt",
        path / "scheduler.pt",
    ]
    if not all(x.exists() for x in core):
        return False

    has_adapter = (
        (path / "adapter_model.safetensors").exists()
        or (path / "adapter_model.bin").exists()
        or (path / "pytorch_model.bin").exists()
        or (path / "model.safetensors").exists()
    )
    return has_adapter


def _looks_like_qwen_model(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "config.json").exists():
        return False
    has_weights = (
        (path / "model.safetensors").exists()
        or (path / "model.safetensors.index.json").exists()
        or bool(list(path.glob("model-*.safetensors")))
    )
    has_tokenizer = (
        (path / "tokenizer.json").exists()
        or (path / "tokenizer_config.json").exists()
    )
    return bool(has_weights and has_tokenizer)


def discover_model_path(requested: str) -> Path:
    """
    Prefer the explicit/default model path. If it does not exist, find a local
    Qwen3-4B-Thinking-2507 style model under /kaggle/input.
    """
    if requested and requested.lower() != "auto":
        p = Path(requested)
        if p.exists():
            return p

    candidates = []

    if KAGGLE_INPUT_ROOT.exists():
        # Fast name-based search first.
        for p in KAGGLE_INPUT_ROOT.rglob("qwen3-4b-thinking-2507"):
            if _looks_like_qwen_model(p):
                candidates.append(p)

        # Fallback: inspect config directories, but only if name search failed.
        if not candidates:
            for cfg in KAGGLE_INPUT_ROOT.rglob("config.json"):
                p = cfg.parent
                if "qwen" in str(p).lower() and _looks_like_qwen_model(p):
                    candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            "Could not find Qwen base model under /kaggle/input. "
            "Attach qwen3-4b-thinking-2507 as a Kaggle Input or pass --model_path."
        )

    # Prefer the path whose name matches most closely.
    candidates = sorted(
        set(candidates),
        key=lambda p: (
            "qwen3-4b-thinking-2507" not in str(p).lower(),
            len(str(p)),
        ),
    )
    return candidates[0]


def _looks_like_arc_data_root(path: Path) -> bool:
    train = path / "train"
    return (
        path.is_dir()
        and (train / "arc2024_training" / "challenges.json").exists()
        and (train / "arc2024_training" / "solutions.json").exists()
        and (train / "arc2024_eval_as_train" / "challenges.json").exists()
        and (train / "arc2024_eval_as_train" / "solutions.json").exists()
        and (train / "arc_agi_2_training" / "challenges.json").exists()
        and (train / "arc_agi_2_training" / "solutions.json").exists()
        and (train / "neurogolf_arcgen" / "arc_gen_families.jsonl").exists()
    )


def discover_data_root(requested: str) -> Path:
    """Find arc_qlora_dataset after it has been saved as a Kaggle Input."""
    if requested and requested.lower() != "auto":
        p = Path(requested)
        if _looks_like_arc_data_root(p):
            return p
        raise FileNotFoundError(
            f"--data_root does not contain the expected ARC training tree: {p}"
        )

    candidates = []
    if KAGGLE_INPUT_ROOT.exists():
        for p in KAGGLE_INPUT_ROOT.rglob("arc_qlora_dataset"):
            if _looks_like_arc_data_root(p):
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            "Could not find arc_qlora_dataset under /kaggle/input. "
            "Attach the Dataset shown in Data Explorer or pass --data_root."
        )

    candidates = sorted(set(candidates), key=lambda p: len(str(p)))
    return candidates[0]


def _cache_files_exist(cache_dir: Path) -> bool:
    needed = [
        cache_dir / "manifest.json",
        cache_dir / "input_ids.int32.bin",
        cache_dir / "offsets.npy",
        cache_dir / "lengths.npy",
        cache_dir / "supervised_starts.npy",
    ]
    return cache_dir.is_dir() and all(p.exists() for p in needed)


def _semantic_cache_config(args):
    """
    Cache identity WITHOUT filesystem paths.

    The old cache stored model_path/data_root in the hash/config. Those paths
    change when /kaggle/working is saved and reattached under /kaggle/input,
    even though the actual 85K token stream is identical. We therefore compare
    only fields that can change the tokenized training stream.
    """
    return {
        "episodes_arc2024_train": int(args.episodes_arc2024_train),
        "episodes_arc2024_eval": int(args.episodes_arc2024_eval),
        "episodes_arc2_train": int(args.episodes_arc2_train),
        "episodes_neurogolf": int(args.episodes_neurogolf),
        "seed": int(args.seed),
        "max_length": int(args.max_length),
        "max_demos": int(args.max_demos),
        "color_permute_prob": float(args.color_permute_prob),
        "cache_format": 1,
    }


def _cache_matches_semantics(cache_dir: Path, args) -> bool:
    if not _cache_files_exist(cache_dir):
        return False
    try:
        manifest = load_json(cache_dir / "manifest.json")
    except Exception:
        return False

    cfg = dict(manifest.get("config") or {})
    for key, value in _semantic_cache_config(args).items():
        if cfg.get(key) != value:
            return False

    expected = (
        int(args.episodes_arc2024_train)
        + int(args.episodes_arc2024_eval)
        + int(args.episodes_arc2_train)
        + int(args.episodes_neurogolf)
    )
    if int(manifest.get("episodes", -1)) != expected:
        return False

    return True


def discover_prebuilt_cache(args) -> Path | None:
    """
    Find the prebuilt read-only cache under /kaggle/input.

    We deliberately do NOT require manifest.model_path/data_root to equal the
    current mounted paths, because Kaggle changes those paths when a run is
    saved as a Dataset/Input.
    """
    requested = getattr(args, "cache_dir", None)

    if requested and requested.lower() not in ("auto", "none"):
        p = Path(requested)
        if not _cache_matches_semantics(p, args):
            raise RuntimeError(
                f"Explicit --cache_dir is missing/incompatible: {p}"
            )
        return p

    candidates = []

    if KAGGLE_INPUT_ROOT.exists():
        # Typical structure:
        # .../arc_qlora_token_cache/3384cef794411770/manifest.json
        for manifest in KAGGLE_INPUT_ROOT.rglob("manifest.json"):
            p = manifest.parent
            if "arc_qlora_token_cache" in str(p) and _cache_matches_semantics(p, args):
                candidates.append(p)

    # Also allow a compatible cache already rebuilt in /kaggle/working.
    work_cache_root = Path(getattr(args, "cache_root", DEFAULT_CACHE_ROOT))
    if work_cache_root.exists():
        for manifest in work_cache_root.rglob("manifest.json"):
            p = manifest.parent
            if _cache_matches_semantics(p, args):
                candidates.append(p)

    if not candidates:
        return None

    # Prefer /kaggle/input to avoid rebuilding/copying 2+ GB into working.
    candidates = sorted(
        set(candidates),
        key=lambda p: (
            not str(p).startswith("/kaggle/input/"),
            len(str(p)),
        ),
    )
    return candidates[0]


def discover_latest_checkpoint(output_dir: Path, requested: str | None) -> Path | None:
    """
    Resolve checkpoint source.

    --resume_from_checkpoint auto/latest:
      choose the highest numbered checkpoint from BOTH attached /kaggle/input
      and the current /kaggle/working output directory.

    An explicit path is used exactly as supplied.
    """
    if requested is None:
        return None

    req = str(requested)
    if req.lower() not in ("auto", "latest"):
        p = Path(req)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {p}")
        if not _checkpoint_is_resumable(p):
            raise RuntimeError(
                f"Checkpoint is incomplete/not resumable: {p}\n"
                "Need trainer_state.json, optimizer.pt, scheduler.pt and adapter/model weights."
            )
        return p

    candidates = []

    if output_dir.exists():
        candidates.extend(output_dir.glob("checkpoint-*"))

    if KAGGLE_INPUT_ROOT.exists():
        candidates.extend(KAGGLE_INPUT_ROOT.rglob("checkpoint-*"))

    candidates = [
        p for p in candidates
        if _checkpoint_is_resumable(p)
    ]

    if not candidates:
        return None

    # Highest step wins; in a tie prefer /kaggle/working.
    candidates.sort(
        key=lambda p: (
            _checkpoint_step(p),
            str(p).startswith("/kaggle/working/"),
        )
    )
    return candidates[-1]


# ============================================================
# HELPERS
# ============================================================

def rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(*args, **kwargs):
    if rank0():
        print(*args, **kwargs, flush=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def grid_to_text(grid: List[List[int]]) -> str:
    """
    Compact ARC grid representation:
      [[0,0,2],[0,2,2]]
    becomes
      002
      022
    """
    return "\n".join(
        "".join(str(int(v)) for v in row)
        for row in grid
    )


def d4_transform(grid: List[List[int]], op: int) -> List[List[int]]:
    """
    Apply one of 8 D4 geometric transforms.
    The SAME transform is applied to every grid in the episode.
    """
    a = np.asarray(grid, dtype=np.int64)

    if op == 0:       # identity
        b = a
    elif op == 1:     # 90
        b = np.rot90(a, 1)
    elif op == 2:     # 180
        b = np.rot90(a, 2)
    elif op == 3:     # 270
        b = np.rot90(a, 3)
    elif op == 4:     # left-right flip
        b = np.fliplr(a)
    elif op == 5:     # up-down flip
        b = np.flipud(a)
    elif op == 6:     # main diagonal transpose
        b = a.T
    elif op == 7:     # anti-diagonal reflection
        b = np.rot90(a.T, 2)
    else:
        raise ValueError(op)

    return np.ascontiguousarray(b).tolist()


def recolor_grid(
    grid: List[List[int]],
    color_map: List[int],
) -> List[List[int]]:
    a = np.asarray(grid, dtype=np.int64)
    lut = np.asarray(color_map, dtype=np.int64)
    return lut[a].tolist()


def augment_episode(
    demos: List[Dict[str, Any]],
    query_input: List[List[int]],
    answer: List[List[int]],
    rng: random.Random,
    color_permute_prob: float,
):
    """
    Apply a task-consistent augmentation:
      - one D4 geometry transform to ALL grids
      - optional non-zero color permutation to ALL grids
      - shuffle demo order
    """
    op = rng.randrange(8)

    demos2 = []
    for p in demos:
        demos2.append({
            "input": d4_transform(p["input"], op),
            "output": d4_transform(p["output"], op),
        })

    query2 = d4_transform(query_input, op)
    answer2 = d4_transform(answer, op)

    if rng.random() < color_permute_prob:
        # Preserve 0 as background; permute 1..9 globally.
        nonzero = list(range(1, 10))
        shuffled = nonzero[:]
        rng.shuffle(shuffled)

        cmap = list(range(10))
        for old, new in zip(nonzero, shuffled):
            cmap[old] = new

        demos2 = [
            {
                "input": recolor_grid(p["input"], cmap),
                "output": recolor_grid(p["output"], cmap),
            }
            for p in demos2
        ]
        query2 = recolor_grid(query2, cmap)
        answer2 = recolor_grid(answer2, cmap)

    rng.shuffle(demos2)
    return demos2, query2, answer2


# ============================================================
# DATA LOADING
# ============================================================

def validate_arc_source(folder: Path, name: str):
    ch = folder / "challenges.json"
    sol = folder / "solutions.json"
    if not ch.exists():
        raise FileNotFoundError(f"{name}: missing {ch}")
    if not sol.exists():
        raise FileNotFoundError(f"{name}: missing {sol}")
    return ch, sol


def load_arc_source(folder: Path, name: str):
    ch_path, sol_path = validate_arc_source(folder, name)
    challenges = load_json(ch_path)
    solutions = load_json(sol_path)

    if set(challenges.keys()) != set(solutions.keys()):
        missing_sol = set(challenges) - set(solutions)
        missing_ch = set(solutions) - set(challenges)
        raise ValueError(
            f"{name}: challenge/solution task IDs do not match. "
            f"missing solutions={len(missing_sol)}, "
            f"missing challenges={len(missing_ch)}"
        )

    return {
        "name": name,
        "challenges": challenges,
        "solutions": solutions,
        "task_ids": sorted(challenges.keys()),
    }


def load_neurogolf_arcgen(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing NeuroGolf file: {path}")

    families = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            family_id = rec["family_id"]
            pairs = rec["arc_gen"]
            if len(pairs) < 2:
                continue
            families[family_id] = pairs

    if not families:
        raise ValueError("No usable NeuroGolf arc-gen families were loaded.")

    return {
        "name": "neurogolf_arcgen",
        "families": families,
        "family_ids": sorted(families.keys()),
    }


def arc_known_pairs(source, task_id: str):
    """
    Convert an ARC supervised task into one pool of known input-output pairs:
      original train demonstrations
      + solved test pair(s)

    This is only called for training sources that have ground-truth solutions.
    """
    task = source["challenges"][task_id]
    solutions = source["solutions"][task_id]

    pairs = [
        {
            "input": p["input"],
            "output": p["output"],
        }
        for p in task["train"]
    ]

    if len(task["test"]) != len(solutions):
        raise ValueError(
            f"{source['name']} task {task_id}: "
            f"{len(task['test'])} test inputs != {len(solutions)} solutions"
        )

    for test_ex, out in zip(task["test"], solutions):
        pairs.append({
            "input": test_ex["input"],
            "output": out,
        })

    return pairs


# ============================================================
# EPISODE SPEC CREATION
# ============================================================

def make_balanced_specs(
    source_name: str,
    item_ids: List[str],
    n_episodes: int,
    seed: int,
):
    """
    Create compact deterministic specs. Every task/family gets sampled
    roughly equally instead of allowing large families to dominate.
    """
    if n_episodes <= 0:
        return []
    if not item_ids:
        raise ValueError(f"No IDs available for {source_name}")

    rng = random.Random(seed)
    ids = list(item_ids)
    rng.shuffle(ids)

    specs = []
    for i in range(n_episodes):
        item_id = ids[i % len(ids)]
        # New episode RNG seed even when an item repeats.
        episode_seed = rng.randrange(0, 2**63 - 1)
        specs.append((source_name, item_id, episode_seed))

        # Re-shuffle at each complete cycle to avoid identical ordering.
        if (i + 1) % len(ids) == 0:
            rng.shuffle(ids)

    return specs


# ============================================================
# TORCH DATASET
# ============================================================

class ArcQLoRADataset(Dataset):
    def __init__(
        self,
        tokenizer,
        arc_sources: Dict[str, Dict[str, Any]],
        neuro_source: Dict[str, Any],
        specs: List[Tuple[str, str, int]],
        max_length: int,
        max_demos: int,
        color_permute_prob: float,
    ):
        self.tokenizer = tokenizer
        self.arc_sources = arc_sources
        self.neuro_source = neuro_source
        self.specs = specs
        self.max_length = int(max_length)
        self.max_demos = int(max_demos)
        self.color_permute_prob = float(color_permute_prob)

    def __len__(self):
        return len(self.specs)

    def _sample_arc_episode(self, source_name, task_id, rng):
        source = self.arc_sources[source_name]
        pairs = arc_known_pairs(source, task_id)

        if len(pairs) < 2:
            raise ValueError(
                f"{source_name}/{task_id} has fewer than 2 known pairs."
            )

        target_idx = rng.randrange(len(pairs))
        target = pairs[target_idx]

        remaining = [
            i for i in range(len(pairs))
            if i != target_idx
        ]

        n_demo = min(self.max_demos, len(remaining))
        demo_idx = rng.sample(remaining, n_demo)
        demos = [pairs[i] for i in demo_idx]

        return demos, target["input"], target["output"]

    def _sample_neuro_episode(self, family_id, rng):
        pairs = self.neuro_source["families"][family_id]

        target_idx = rng.randrange(len(pairs))
        target = pairs[target_idx]

        # Sample demos without materializing a gigantic list repeatedly.
        # Families are ~250 pairs, so this is cheap.
        candidates = [
            i for i in range(len(pairs))
            if i != target_idx
        ]
        n_demo = min(self.max_demos, len(candidates))
        demo_idx = rng.sample(candidates, n_demo)
        demos = [pairs[i] for i in demo_idx]

        return demos, target["input"], target["output"]

    @staticmethod
    def _messages_from_episode(demos, query_input):
        """
        Match the ARC direct-grid style:
          user      = input grid
          assistant = output grid
          ...
          final user = query grid
        """
        messages = []

        for pair in demos:
            messages.append({
                "role": "user",
                "content": grid_to_text(pair["input"]),
            })
            messages.append({
                "role": "assistant",
                "content": grid_to_text(pair["output"]),
            })

        messages.append({
            "role": "user",
            "content": grid_to_text(query_input),
        })

        return messages

    def _tokenize_completion_only(self, demos, query_input, answer):
        """
        Qwen3-4B-Thinking-2507's chat template automatically opens <think>
        at the final generation prompt.

        We let the OFFICIAL LOCAL tokenizer template format both prompt and
        full assistant response. With an assistant answer that has no
        reasoning_content, the full template produces an empty thinking block
        followed by the target grid.

        Loss is masked over the whole prompt. Only the final assistant suffix
        (including the empty-think close and target grid) is trained.
        """
        # If an unusually large ARC task exceeds max_length, progressively
        # remove demos while preserving at least one demonstration.
        current_demos = list(demos)

        while True:
            prompt_messages = self._messages_from_episode(
                current_demos,
                query_input,
            )

            full_messages = prompt_messages + [{
                "role": "assistant",
                "content": grid_to_text(answer),
            }]

            prompt_text = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            full_text = self.tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            if not full_text.startswith(prompt_text):
                # The official Qwen Thinking template should satisfy this.
                # Fail loudly rather than silently producing wrong label masks.
                raise RuntimeError(
                    "Tokenizer chat template full text does not start with "
                    "generation-prompt text. Cannot create a safe completion "
                    "loss mask."
                )

            completion_text = full_text[len(prompt_text):]

            # Tokenize prompt/completion separately so BPE merging across the
            # masking boundary cannot move the target boundary.
            prompt_ids = self.tokenizer(
                prompt_text,
                add_special_tokens=False,
            )["input_ids"]

            completion_ids = self.tokenizer(
                completion_text,
                add_special_tokens=False,
            )["input_ids"]

            total_len = len(prompt_ids) + len(completion_ids)

            if total_len <= self.max_length:
                break

            if len(current_demos) > 1:
                # Keep query + answer intact; reduce context first.
                current_demos = current_demos[1:]
                continue

            # One demo + query + answer should fit for normal ARC <=30x30.
            # If it still does not, keep the answer intact and retain the
            # latest part of the prompt. This path should be extremely rare.
            max_prompt = self.max_length - len(completion_ids)
            if max_prompt <= 0:
                raise RuntimeError(
                    "Target completion itself exceeds max_length. "
                    "Increase --max_length."
                )
            prompt_ids = prompt_ids[-max_prompt:]
            break

        input_ids = prompt_ids + completion_ids
        labels = (
            [-100] * len(prompt_ids)
            + completion_ids
        )

        # Safety: at least one supervised token.
        if not completion_ids:
            raise RuntimeError("Empty assistant completion.")

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    def __getitem__(self, idx):
        source_name, item_id, episode_seed = self.specs[idx]
        rng = random.Random(episode_seed)

        if source_name == "neurogolf_arcgen":
            demos, query_input, answer = self._sample_neuro_episode(
                item_id,
                rng,
            )
        else:
            demos, query_input, answer = self._sample_arc_episode(
                source_name,
                item_id,
                rng,
            )

        demos, query_input, answer = augment_episode(
            demos=demos,
            query_input=query_input,
            answer=answer,
            rng=rng,
            color_permute_prob=self.color_permute_prob,
        )

        return self._tokenize_completion_only(
            demos=demos,
            query_input=query_input,
            answer=answer,
        )


# ============================================================
# COLLATOR
# ============================================================

@dataclass
class CompletionOnlyPadCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(self, features):
        max_len = max(len(x["input_ids"]) for x in features)

        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = int(math.ceil(max_len / m) * m)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        batch_input_ids = []
        batch_attention = []
        batch_labels = []

        for x in features:
            n = len(x["input_ids"])
            pad_n = max_len - n

            batch_input_ids.append(
                x["input_ids"] + [pad_id] * pad_n
            )
            batch_attention.append(
                x["attention_mask"] + [0] * pad_n
            )
            batch_labels.append(
                x["labels"] + [-100] * pad_n
            )

        return {
            "input_ids": torch.tensor(
                batch_input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                batch_attention,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                batch_labels,
                dtype=torch.long,
            ),
        }




# ============================================================
# PRETOKENIZED MEMMAP CACHE (FAST PATH)
# ============================================================

DEFAULT_CACHE_ROOT = "/kaggle/working/arc_qlora_token_cache"


def _cache_config(args):
    """Everything that can change the deterministic 85K token stream."""
    return {
        "model_path": str(Path(args.model_path)),
        "data_root": str(Path(args.data_root)),
        "episodes_arc2024_train": int(args.episodes_arc2024_train),
        "episodes_arc2024_eval": int(args.episodes_arc2024_eval),
        "episodes_arc2_train": int(args.episodes_arc2_train),
        "episodes_neurogolf": int(args.episodes_neurogolf),
        "seed": int(args.seed),
        "max_length": int(args.max_length),
        "max_demos": int(args.max_demos),
        "color_permute_prob": float(args.color_permute_prob),
        "cache_format": 1,
    }


def _cache_key(args):
    payload = json.dumps(
        _cache_config(args), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _cache_dir(args):
    return Path(args.cache_root) / _cache_key(args)


def _valid_cache(path: Path, args):
    manifest_path = path / "manifest.json"
    ids_path = path / "input_ids.int32.bin"
    offsets_path = path / "offsets.npy"
    starts_path = path / "supervised_starts.npy"
    lengths_path = path / "lengths.npy"

    needed = [
        manifest_path, ids_path, offsets_path, starts_path, lengths_path
    ]
    if not all(x.exists() for x in needed):
        return False

    try:
        manifest = load_json(manifest_path)
    except Exception:
        return False

    return manifest.get("config") == _cache_config(args)


def _build_sources_and_specs(args):
    """Load TRAIN sources only and reproduce the original deterministic specs."""
    data_root = Path(args.data_root)
    train_root = data_root / "train"

    arc_sources = {
        "arc2024_training": load_arc_source(
            train_root / "arc2024_training", "arc2024_training"
        ),
        "arc2024_eval_as_train": load_arc_source(
            train_root / "arc2024_eval_as_train", "arc2024_eval_as_train"
        ),
        "arc_agi_2_training": load_arc_source(
            train_root / "arc_agi_2_training", "arc_agi_2_training"
        ),
    }

    neuro_source = load_neurogolf_arcgen(
        train_root / "neurogolf_arcgen" / "arc_gen_families.jsonl"
    )

    specs = []
    specs += make_balanced_specs(
        "arc2024_training",
        arc_sources["arc2024_training"]["task_ids"],
        args.episodes_arc2024_train,
        args.seed + 101,
    )
    specs += make_balanced_specs(
        "arc2024_eval_as_train",
        arc_sources["arc2024_eval_as_train"]["task_ids"],
        args.episodes_arc2024_eval,
        args.seed + 202,
    )
    specs += make_balanced_specs(
        "arc_agi_2_training",
        arc_sources["arc_agi_2_training"]["task_ids"],
        args.episodes_arc2_train,
        args.seed + 303,
    )
    specs += make_balanced_specs(
        "neurogolf_arcgen",
        neuro_source["family_ids"],
        args.episodes_neurogolf,
        args.seed + 404,
    )

    # Exactly the same final ordering as the original trainer.
    random.Random(args.seed + 999).shuffle(specs)
    return arc_sources, neuro_source, specs


def build_token_cache(args, target: Path):
    """
    Tokenize/augment all episodes ONCE on CPU and write a compact memmap cache.

    Only input_ids are stored. labels are reconstructed from supervised_start,
    so the cache is about half the size of storing both input_ids and labels.
    """
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    print("=" * 72, flush=True)
    print("PRETOKENIZE CACHE â€” one-time CPU stage", flush=True)
    print("cache:", target, flush=True)
    print("This keeps every requested episode; it does NOT reduce 85K.", flush=True)
    print("=" * 72, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        raise RuntimeError("The local Qwen tokenizer has no chat_template.")

    arc_sources, neuro_source, specs = _build_sources_and_specs(args)

    raw_dataset = ArcQLoRADataset(
        tokenizer=tokenizer,
        arc_sources=arc_sources,
        neuro_source=neuro_source,
        specs=specs,
        max_length=args.max_length,
        max_demos=args.max_demos,
        color_permute_prob=args.color_permute_prob,
    )

    tmp = Path(str(target) + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    ids_file = tmp / "input_ids.int32.bin"
    offsets = [0]
    lengths = np.empty(len(raw_dataset), dtype=np.int32)
    starts = np.empty(len(raw_dataset), dtype=np.int32)

    total_tokens = 0
    t0 = time.time()

    with ids_file.open("wb") as f:
        for i in range(len(raw_dataset)):
            item = raw_dataset[i]
            ids = item["input_ids"]
            labels = item["labels"]

            # First supervised token. The original dataset always has >=1.
            try:
                supervised_start = next(
                    j for j, y in enumerate(labels) if y != -100
                )
            except StopIteration:
                raise RuntimeError(f"Episode {i} has no supervised tokens")

            arr = np.asarray(ids, dtype=np.int32)
            arr.tofile(f)

            n = int(arr.size)
            total_tokens += n
            lengths[i] = n
            starts[i] = int(supervised_start)
            offsets.append(total_tokens)

            if (i + 1) % 1000 == 0 or (i + 1) == len(raw_dataset):
                elapsed = time.time() - t0
                rate = (i + 1) / max(elapsed, 1e-9)
                eta = (len(raw_dataset) - i - 1) / max(rate, 1e-9)
                print(
                    f"[cache] {i+1:,}/{len(raw_dataset):,} | "
                    f"{rate:.1f} ep/s | ETA {eta/60:.1f} min",
                    flush=True,
                )

    np.save(tmp / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(tmp / "lengths.npy", lengths)
    np.save(tmp / "supervised_starts.npy", starts)

    percentiles = {
        str(p): float(np.percentile(lengths, p))
        for p in [50, 75, 90, 95, 99, 99.5, 100]
    }

    manifest = {
        "config": _cache_config(args),
        "episodes": int(len(raw_dataset)),
        "total_tokens": int(total_tokens),
        "mean_length": float(lengths.mean()),
        "length_percentiles": percentiles,
        "build_seconds": float(time.time() - t0),
        "dtype": "int32",
    }

    with (tmp / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    os.replace(tmp, target)

    print("[cache] COMPLETE", flush=True)
    print("[cache] episodes    :", f"{len(raw_dataset):,}", flush=True)
    print("[cache] mean tokens :", f"{lengths.mean():.1f}", flush=True)
    print("[cache] P95 tokens  :", f"{percentiles['95']:.0f}", flush=True)
    print("[cache] P99 tokens  :", f"{percentiles['99']:.0f}", flush=True)
    print("[cache] MAX tokens  :", f"{percentiles['100']:.0f}", flush=True)
    print("[cache] path        :", target, flush=True)


def ensure_token_cache(args):
    """
    Reuse a compatible prebuilt cache from /kaggle/input whenever possible.
    Only build a new cache under writable /kaggle/working when no compatible
    cache can be found.
    """
    if not args.rebuild_cache:
        prebuilt = discover_prebuilt_cache(args)
        if prebuilt is not None:
            if int(os.environ.get("RANK", "0")) == 0:
                print(
                    "[cache] REUSING PREBUILT READ-ONLY CACHE:",
                    prebuilt,
                    flush=True,
                )
            return prebuilt

    # Fallback: original writable cache behavior.
    target = _cache_dir(args)

    if args.rebuild_cache and int(os.environ.get("RANK", "0")) == 0:
        if target.exists():
            shutil.rmtree(target)

    if _valid_cache(target, args):
        return target

    rank = int(os.environ.get("RANK", "0"))
    local_rank_present = os.environ.get("LOCAL_RANK") is not None

    if (not local_rank_present) or rank == 0:
        build_token_cache(args, target)
        return target

    print(f"[rank {rank}] waiting for token cache...", flush=True)
    deadline = time.time() + 3 * 60 * 60
    while time.time() < deadline:
        if _valid_cache(target, args):
            return target
        time.sleep(2.0)

    raise TimeoutError("Timed out waiting for rank-0 token cache build.")


class PretokenizedMemmapDataset(Dataset):
    """
    Read-only, low-RAM dataset shared efficiently by all four DDP ranks.

    `runtime_max_tokens` is an L4 safety cap applied only at read time.
    It DOES NOT rebuild or modify the 85K cache and DOES NOT remove episodes.

    If a cached sequence is longer than the cap, tokens are removed only from
    the LEFT side of the masked prompt. The complete supervised assistant
    completion/target is preserved byte-for-byte/token-for-token.
    """
    def __init__(self, cache_dir: Path, runtime_max_tokens: int = 0):
        self.cache_dir = Path(cache_dir)
        self.runtime_max_tokens = int(runtime_max_tokens)

        if self.runtime_max_tokens < 0:
            raise ValueError("--runtime_max_tokens must be >= 0")

        self.manifest = load_json(self.cache_dir / "manifest.json")
        self.offsets = np.load(
            self.cache_dir / "offsets.npy", mmap_mode="r"
        )
        self.lengths = np.load(
            self.cache_dir / "lengths.npy", mmap_mode="r"
        )
        self.starts = np.load(
            self.cache_dir / "supervised_starts.npy", mmap_mode="r"
        )
        self.ids = np.memmap(
            self.cache_dir / "input_ids.int32.bin",
            dtype=np.int32,
            mode="r",
        )

        if self.runtime_max_tokens > 0:
            # Validate once up-front that every completion itself fits the cap.
            # completion_len = total_len - supervised_start
            completion_lengths = (
                self.lengths.astype(np.int64)
                - self.starts.astype(np.int64)
            )
            max_completion = int(completion_lengths.max())
            if max_completion > self.runtime_max_tokens:
                raise RuntimeError(
                    "runtime_max_tokens is smaller than at least one supervised "
                    f"target: max target={max_completion}, "
                    f"cap={self.runtime_max_tokens}. Increase the cap; targets "
                    "are never truncated."
                )

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, idx):
        a = int(self.offsets[idx])
        b = int(self.offsets[idx + 1])
        sup = int(self.starts[idx])

        # Copy this one sample only; the full corpus stays memory-mapped.
        ids = self.ids[a:b].astype(np.int64, copy=True).tolist()
        original_len = len(ids)

        if self.runtime_max_tokens > 0 and original_len > self.runtime_max_tokens:
            completion_len = original_len - sup

            # Safety invariant: never truncate a supervised target token.
            if completion_len > self.runtime_max_tokens:
                raise RuntimeError(
                    f"Episode {idx}: supervised completion has {completion_len} "
                    f"tokens but runtime cap is {self.runtime_max_tokens}. "
                    "Refusing to truncate target."
                )

            # Remove exactly enough tokens from the LEFT side of the prompt.
            # Since completion_len <= cap, cut <= sup is guaranteed.
            cut = original_len - self.runtime_max_tokens
            if cut > sup:
                raise RuntimeError(
                    f"Episode {idx}: runtime truncation would enter the target "
                    f"(cut={cut}, supervised_start={sup})."
                )

            ids = ids[cut:]
            sup = sup - cut

        labels = [-100] * sup + ids[sup:]

        # Final invariants.
        if len(ids) != len(labels):
            raise RuntimeError(f"Episode {idx}: input/label length mismatch")
        if not any(y != -100 for y in labels):
            raise RuntimeError(f"Episode {idx}: no supervised target tokens")

        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": labels,
            "length": len(ids),
            "original_length": original_len,
        }


# ============================================================
# AUTO TORCHRUN
# ============================================================

def maybe_auto_launch_ddp(args):
    """
    Make this work with:
        python train_arc_qlora_l4x4.py

    If not already inside torchrun and >=2 GPUs exist, relaunch with
    torch.distributed.run. Defaults to 4 GPUs.
    """
    if os.environ.get("LOCAL_RANK") is not None:
        return False

    n_cuda = torch.cuda.device_count()

    if args.no_auto_torchrun or n_cuda <= 1:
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

    # Forward original CLI args and prevent an accidental second launcher.
    forwarded = [
        a for a in sys.argv[1:]
        if a != "--no_auto_torchrun"
    ]
    cmd += forwarded
    cmd += ["--no_auto_torchrun"]

    print(
        f"[launcher] Detected {n_cuda} CUDA GPUs. "
        f"Launching DDP with {nproc} processes.",
        flush=True,
    )
    print("[launcher]", " ".join(cmd), flush=True)

    subprocess.run(cmd, check=True)
    return True


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    p.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)

    p.add_argument("--num_gpus", type=int, default=4)
    p.add_argument("--no_auto_torchrun", action="store_true")
    p.add_argument(
        "--check_only",
        action="store_true",
        help="Only discover/validate model, data, cache and checkpoint; do not launch GPUs.",
    )

    # Episode counts.
    p.add_argument(
        "--episodes_arc2024_train",
        type=int,
        default=DEFAULT_EPISODES["arc2024_training"],
    )
    p.add_argument(
        "--episodes_arc2024_eval",
        type=int,
        default=DEFAULT_EPISODES["arc2024_eval_as_train"],
    )
    p.add_argument(
        "--episodes_arc2_train",
        type=int,
        default=DEFAULT_EPISODES["arc_agi_2_training"],
    )
    p.add_argument(
        "--episodes_neurogolf",
        type=int,
        default=DEFAULT_EPISODES["neurogolf_arcgen"],
    )

    p.add_argument("--seed", type=int, default=42)

    # Context / augmentation.
    p.add_argument("--max_length", type=int, default=8192)
    p.add_argument(
        "--runtime_max_tokens",
        type=int,
        default=5632,
        help=(
            "Runtime safety cap applied AFTER reading the pretokenized cache. "
            "Long samples are LEFT-truncated only from the masked prompt so the "
            "entire supervised assistant target is preserved. 0 disables the cap."
        ),
    )
    p.add_argument("--max_demos", type=int, default=3)
    p.add_argument("--color_permute_prob", type=float, default=0.60)

    # LoRA.
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # Optimization.
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--logging_steps", type=int, default=10)
    # Resume version saves more frequently so a rare GPU crash loses less work.
    p.add_argument("--save_steps", type=int, default=250)
    p.add_argument("--dataloader_workers", type=int, default=0)

    # FAST path. 85K episode counts are unchanged.
    p.add_argument(
        "--cache_root",
        type=str,
        default=DEFAULT_CACHE_ROOT,
        help="Writable cache root used only when no compatible prebuilt cache is found.",
    )
    p.add_argument(
        "--cache_dir",
        type=str,
        default="auto",
        help=(
            "Direct prebuilt cache directory. 'auto' searches /kaggle/input for "
            "arc_qlora_token_cache/<key> and ignores moved filesystem paths."
        ),
    )
    p.add_argument("--rebuild_cache", action="store_true")
    p.add_argument(
        "--checkpointing_mode",
        choices=["auto", "on", "off"],
        default="on",
        help=(
            "auto: disable gradient checkpointing when the longest cached "
            "sequence is <=4096 tokens, otherwise keep it on"
        ),
    )
    p.add_argument(
        "--checkpoint_auto_threshold",
        type=int,
        default=4096,
    )
    p.add_argument(
        "--attn_implementation",
        choices=["sdpa", "eager"],
        default="sdpa",
        help=(
            "Default SDPA for long ARC sequences. It is more memory-efficient "
            "than eager attention for the cached 7K-8K token tail on L4."
        ),
    )
    p.add_argument(
        "--group_by_length",
        action="store_true",
        help="Useful mainly when --batch_size > 1; leave off for exact resume ordering.",
    )

    p.add_argument(
        "--optimizer",
        choices=["adamw_bnb_8bit", "adamw_torch", "paged_adamw_8bit"],
        default="adamw_bnb_8bit",
        help=(
            "Optimizer for training/resume. Default is non-paged AdamW8bit because "
            "bitsandbytes paged optimizers are known to fail when resuming checkpoints "
            "under multi-GPU DDP. Use adamw_torch as the most conservative fallback."
        ),
    )

    p.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default="auto",
        help=(
            "Default 'auto' resumes from the highest checkpoint-N found under "
            "/kaggle/input or the current output_dir. Use 'none' for a fresh run."
        ),
    )

    return p.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    # --------------------------------------------------------
    # RESOLVE MOVED KAGGLE INPUT ASSETS
    # --------------------------------------------------------
    # The saved Dataset/Input can have a different mount path from the original
    # /kaggle/working run. Resolve actual mounted paths first.
    resolved_model = discover_model_path(args.model_path)
    resolved_data = discover_data_root(args.data_root)

    args.model_path = str(resolved_model)
    args.data_root = str(resolved_data)

    # "none" explicitly disables resume.
    if (
        args.resume_from_checkpoint is not None
        and str(args.resume_from_checkpoint).lower() == "none"
    ):
        args.resume_from_checkpoint = None

    # --------------------------------------------------------
    # REUSE PREBUILT TOKEN CACHE BEFORE 4-GPU LAUNCH
    # --------------------------------------------------------
    # This should point directly at the read-only cache inside /kaggle/input.
    # It does NOT copy or retokenize the 85K episodes.
    cache_dir = ensure_token_cache(args)

    preview_checkpoint = discover_latest_checkpoint(
        output_dir=Path(args.output_dir),
        requested=args.resume_from_checkpoint,
    )

    if os.environ.get("LOCAL_RANK") is None:
        print("=" * 72, flush=True)
        print("RESUME INPUT ASSETS", flush=True)
        print("model       :", args.model_path, flush=True)
        print("data        :", args.data_root, flush=True)
        print("token cache :", cache_dir, flush=True)
        print(
            "checkpoint  :",
            preview_checkpoint if preview_checkpoint is not None else "NONE",
            flush=True,
        )
        if preview_checkpoint is not None:
            print(
                "resume step :",
                _checkpoint_step(preview_checkpoint),
                flush=True,
            )
        print("output      :", args.output_dir, flush=True)
        print("attention   :", args.attn_implementation, flush=True)
        print("checkpointing:", args.checkpointing_mode, flush=True)
        print("=" * 72, flush=True)

    if args.check_only:
        print("[check_only] Asset validation complete. No GPU training launched.", flush=True)
        return

    if maybe_auto_launch_ddp(args):
        return

    # --------------------------------------------------------
    # Distributed rank / GPU binding
    # --------------------------------------------------------
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_rank = int(os.environ.get("RANK", "0"))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training script.")

    torch.cuda.set_device(local_rank)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    set_seed(args.seed + global_rank)

    model_path = Path(args.model_path)
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist:\n{model_path}")
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist:\n{data_root}")

    # /kaggle/input is read-only; all new state is written here.
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Diagnostics + cache statistics
    # --------------------------------------------------------
    try:
        import transformers
        import peft
        import bitsandbytes as bnb
        import accelerate

        log("=" * 72)
        log("FAST ARC QLoRA RESUME â€” Qwen3-4B-Thinking-2507 â€” L4 x4")
        log("=" * 72)
        log("transformers :", transformers.__version__)
        log("peft         :", peft.__version__)
        log("bitsandbytes :", bnb.__version__)
        log("accelerate   :", accelerate.__version__)
        log("torch        :", torch.__version__)
        log("world_size   :", world_size)
        log("model_path   :", model_path)
        log("data_root    :", data_root)
        log("output_dir   :", output_dir)
        log("token_cache  :", cache_dir)
        log("cache mode   :", (
            "READ-ONLY INPUT REUSE"
            if str(cache_dir).startswith("/kaggle/input/")
            else "WRITABLE WORKING CACHE"
        ))
        log()
    except Exception as e:
        raise RuntimeError(
            "Required packages are missing/broken. Need: "
            "transformers, peft, accelerate, bitsandbytes."
        ) from e

    print(
        f"[rank {global_rank}] local_rank={local_rank} "
        f"GPU={torch.cuda.get_device_name(local_rank)}",
        flush=True,
    )

    manifest = load_json(Path(cache_dir) / "manifest.json")
    total_episodes = int(manifest["episodes"])
    max_cached_len = int(float(manifest["length_percentiles"]["100"]))

    expected_episodes = (
        args.episodes_arc2024_train
        + args.episodes_arc2024_eval
        + args.episodes_arc2_train
        + args.episodes_neurogolf
    )
    if total_episodes != expected_episodes:
        raise RuntimeError(
            f"Cache has {total_episodes} episodes; expected {expected_episodes}."
        )

    benchmark_dir = data_root / "benchmark" / "arc_agi_2_evaluation"

    log("Episode plan (UNCHANGED):")
    log(f"  ARC2024 training       : {args.episodes_arc2024_train:,}")
    log(f"  ARC2024 eval-as-train  : {args.episodes_arc2024_eval:,}")
    log(f"  ARC-AGI-2 training     : {args.episodes_arc2_train:,}")
    log(f"  NeuroGolf arc-gen      : {args.episodes_neurogolf:,}")
    log(f"  TOTAL                  : {total_episodes:,}")
    log("  Locked benchmark       :", benchmark_dir)
    log()
    log("Cached token lengths:")
    log(f"  mean : {manifest['mean_length']:.1f}")
    for p in ["50", "90", "95", "99", "100"]:
        log(f"  P{p:>3s} : {manifest['length_percentiles'][p]:.0f}")
    log()

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if tokenizer.chat_template is None:
        raise RuntimeError("The local Qwen tokenizer has no chat_template.")

    # --------------------------------------------------------
    # Gradient-checkpoint policy
    # --------------------------------------------------------
    if args.checkpointing_mode == "on":
        use_gc = True
    elif args.checkpointing_mode == "off":
        use_gc = False
    else:
        # Conservative auto mode: turn it off only when every cached sample is
        # at most 4096 tokens (threshold is configurable).
        use_gc = max_cached_len > args.checkpoint_auto_threshold

    log(
        "Gradient checkpointing :",
        "ON" if use_gc else "OFF",
        f"(mode={args.checkpointing_mode}, max_cached={max_cached_len})",
    )

    # --------------------------------------------------------
    # 4-bit QLoRA model â€” one model copy per L4
    # --------------------------------------------------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        quantization_config=bnb_config,
        device_map={"": local_rank},
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False

    if use_gc:
        try:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
            )
    else:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=False,
        )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)

    if rank0():
        model.print_trainable_parameters()

    # --------------------------------------------------------
    # FAST dataset: no tokenizer, no augmentation, no JSON lookup in __getitem__
    # --------------------------------------------------------
    train_dataset = PretokenizedMemmapDataset(
        cache_dir,
        runtime_max_tokens=args.runtime_max_tokens,
    )
    collator = CompletionOnlyPadCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
    )

    if args.runtime_max_tokens > 0:
        runtime_truncated = int(
            np.count_nonzero(train_dataset.lengths > args.runtime_max_tokens)
        )
    else:
        runtime_truncated = 0

    sample = train_dataset[0]
    supervised_tokens = sum(int(x != -100) for x in sample["labels"])
    log()
    log("Sanity cached sample:")
    log("  tokens            :", len(sample["input_ids"]))
    log("  supervised tokens :", supervised_tokens)
    if supervised_tokens <= 0:
        raise RuntimeError("No supervised assistant tokens in cached sample.")

    effective_batch = args.batch_size * args.grad_accum * world_size

    log()
    log("Training configuration:")
    log("  GPUs                  :", world_size)
    log("  episodes              :", f"{total_episodes:,}")
    log("  cache max_length      :", args.max_length)
    log("  runtime token cap     :", args.runtime_max_tokens if args.runtime_max_tokens > 0 else "DISABLED")
    log("  episodes over cap     :", f"{runtime_truncated:,}")
    log("  target truncation     : NEVER")
    log("  LoRA r/alpha          :", args.lora_r, args.lora_alpha)
    log("  per-GPU batch         :", args.batch_size)
    log("  gradient accumulation :", args.grad_accum)
    log("  effective batch       :", effective_batch)
    log("  learning rate         :", args.learning_rate)
    log("  optimizer             :", args.optimizer)
    log("  epochs                :", args.epochs)
    log("  attention             :", args.attn_implementation)
    log("  gradient checkpoint   :", use_gc)
    if (
        args.optimizer == "adamw_bnb_8bit"
        and args.attn_implementation == "sdpa"
        and use_gc
    ):
        log("  resume safety         : NON-PAGED AdamW8bit + SDPA + GC ON")
    log("  pretokenized memmap   : YES")
    log("  group_by_length       :", args.group_by_length)
    log("  precision             : BF16 compute + NF4 base")
    log()

    # IMPORTANT RESUME FIX:
    # - Resume with NON-PAGED AdamW8bit to avoid the paged-optimizer DDP
    #   restore failure seen previously.
    # - Use SDPA by default because the cache contains sequences up to ~8K
    #   tokens; eager attention can OOM during backward on an L4.
    # - Keep gradient checkpointing ON by default.
    #
    # 85K episodes, LoRA r=64/alpha=128, LR and effective batch are unchanged.
    ta_kwargs = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        optim=args.optimizer,
        bf16=True,
        fp16=False,
        tf32=True,
        gradient_checkpointing=use_gc,
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="no",
        report_to="none",
        dataloader_num_workers=args.dataloader_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
        save_on_each_node=False,
        group_by_length=args.group_by_length,
    )

    if use_gc:
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # Avoid worker-restart overhead when using >0 loader workers.
    if args.dataloader_workers > 0:
        ta_kwargs["dataloader_persistent_workers"] = True
        ta_kwargs["dataloader_prefetch_factor"] = 4

    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    # --------------------------------------------------------
    # RESUME FROM THE HIGHEST AVAILABLE CHECKPOINT
    # --------------------------------------------------------
    # The source checkpoint may live in read-only /kaggle/input while all NEW
    # checkpoints are written to output_dir under /kaggle/working.
    resume_path = discover_latest_checkpoint(
        output_dir=output_dir,
        requested=args.resume_from_checkpoint,
    )

    if rank0():
        if resume_path is None:
            log("[resume] No checkpoint selected/found -> starting from step 0.")
        else:
            log(
                "[resume] Loading checkpoint:",
                resume_path,
                f"(step={_checkpoint_step(resume_path)})",
            )
            log("[resume] New checkpoints will be written to:", output_dir)
            if args.optimizer == "adamw_bnb_8bit":
                log(
                    "[resume] SAFE MODE: non-paged AdamW8bit + SDPA-capable "
                    "resume configuration."
                )
            elif args.optimizer == "paged_adamw_8bit":
                log(
                    "[resume] WARNING: paged_adamw_8bit may reproduce the "
                    "multi-GPU resume invalid-argument crash."
                )

    start = time.time()
    train_result = trainer.train(
        resume_from_checkpoint=str(resume_path) if resume_path else None
    )
    elapsed = time.time() - start

    # --------------------------------------------------------
    # Save FINAL LoRA adapter
    # --------------------------------------------------------
    final_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_dir))

    if rank0():
        tokenizer.save_pretrained(str(final_dir))

        metrics = dict(train_result.metrics)
        metrics["wall_time_seconds"] = elapsed
        metrics["world_size"] = world_size
        metrics["effective_batch_size"] = effective_batch
        metrics["total_episodes"] = total_episodes
        metrics["token_cache"] = str(cache_dir)
        metrics["gradient_checkpointing"] = use_gc
        metrics["attn_implementation"] = args.attn_implementation
        metrics["runtime_max_tokens"] = args.runtime_max_tokens
        metrics["runtime_truncated_episodes"] = runtime_truncated
        metrics["resume_checkpoint"] = (
            str(resume_path) if resume_path is not None else None
        )

        with (output_dir / "train_metrics.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        run_config = {
            "model_path": str(model_path),
            "data_root": str(data_root),
            "output_dir": str(output_dir),
            "resume_checkpoint": (
                str(resume_path) if resume_path is not None else None
            ),
            "episode_counts": {
                "arc2024_training": args.episodes_arc2024_train,
                "arc2024_eval_as_train": args.episodes_arc2024_eval,
                "arc_agi_2_training": args.episodes_arc2_train,
                "neurogolf_arcgen": args.episodes_neurogolf,
            },
            "locked_benchmark": str(benchmark_dir),
            "max_length": args.max_length,
            "runtime_max_tokens": args.runtime_max_tokens,
            "runtime_truncated_episodes": runtime_truncated,
            "target_truncation": "never",
            "max_demos": args.max_demos,
            "color_permute_prob": args.color_permute_prob,
            "token_cache": str(cache_dir),
            "cache_stats": manifest,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "targets": [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ],
            },
            "training": {
                "learning_rate": args.learning_rate,
                "optimizer": args.optimizer,
                "epochs": args.epochs,
                "per_device_batch_size": args.batch_size,
                "gradient_accumulation": args.grad_accum,
                "world_size": world_size,
                "effective_batch_size": effective_batch,
                "gradient_checkpointing": use_gc,
                "checkpointing_mode": args.checkpointing_mode,
                "attention": args.attn_implementation,
                "group_by_length": args.group_by_length,
                "precision": "NF4 4-bit base + BF16 compute",
            },
        }

        with (output_dir / "run_config.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(run_config, f, ensure_ascii=False, indent=2)

        log()
        log("=" * 72)
        log("TRAINING COMPLETE")
        log("Final adapter :", final_dir)
        log("Metrics       :", output_dir / "train_metrics.json")
        log("Run config    :", output_dir / "run_config.json")
        log("Wall time     :", f"{elapsed/3600:.2f} h")
        log("=" * 72)


if __name__ == "__main__":
    main()

