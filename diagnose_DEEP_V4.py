#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle preflight diagnostics for ARC_DEEP V4.1 FIXED."""

from __future__ import annotations
import argparse, json, os, sys
from collections import Counter
from pathlib import Path

EXPECTED_CONCEPTS = [
    "AboveBelow","Center","CleanUp","CompleteShape","Copy","Count",
    "ExtendToBoundary","ExtractObjects","FilledNotFilled",
    "HorizontalVertical","InsideOutside","MoveToBoundary","Order",
    "SameDifferent","TopBottom2D","TopBottom3D",
]

def find_corpus(root: Path):
    found=[]
    if not root.exists():
        return found
    for p in root.rglob("corpus"):
        try:
            names={q.name for q in p.iterdir() if q.is_dir()}
            if set(EXPECTED_CONCEPTS).issubset(names):
                found.append(p)
        except Exception:
            pass
    return found

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", default=None)
    ap.add_argument("--search_root", default="/kaggle/input")
    a=ap.parse_args()

    print("="*80)
    print("ARC_DEEP V4.1 FIXED DIAGNOSTIC")
    print("="*80)
    print("python:", sys.version.split()[0])

    try:
        from importlib.metadata import version as pkg_version
        try:
            bnb_v = pkg_version("bitsandbytes")
        except Exception:
            bnb_v = None
        print("bitsandbytes:", bnb_v)
    except Exception as e:
        print("bitsandbytes check FAILED:", repr(e))

    try:
        import torch
        print("torch:", torch.__version__)
        print("CUDA:", torch.cuda.is_available())
        print("GPU count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    except Exception as e:
        print("torch check FAILED:", repr(e))

    here=Path(__file__).resolve().parent
    required=[
        "arc_program_synthesis_DEEP_COMPLETE.py",
        "build_meta_router_training_data_DEEP_V4.py",
        "train_meta_router_DEEP_V4.py",
        "meta_router_runtime_DEEP_V4.py",
    ]
    for name in required:
        p=here/name
        print(f"{name}: {'OK' if p.exists() else 'MISSING'} -> {p}")

    if a.corpus_dir:
        corpora=[Path(a.corpus_dir)]
    else:
        corpora=find_corpus(Path(a.search_root))

    if not corpora:
        print("ConceptARC: NOT FOUND")
        raise SystemExit(2)

    corpus=corpora[0]
    print("ConceptARC:", corpus)

    n_tasks=0
    train_counts=Counter()
    test_counts=Counter()
    anomalies=[]
    for c in EXPECTED_CONCEPTS:
        files=sorted((corpus/c).glob("*.json"))
        print(f"  {c:20s}: {len(files)} JSON")
        for p in files:
            t=json.loads(p.read_text(encoding="utf-8"))
            nt=len(t.get("train",[])); nq=len(t.get("test",[]))
            train_counts[nt]+=1;test_counts[nq]+=1;n_tasks+=1
            if not(1<=nt<=4) or nq!=3:
                anomalies.append((f"{c}/{p.stem}",nt,nq))

    print("tasks:", n_tasks)
    print("train-count distribution:", dict(sorted(train_counts.items())))
    print("test-count distribution :", dict(sorted(test_counts.items())))
    print("non-canonical tasks:", len(anomalies))
    for row in anomalies[:30]:
        print("  ",row)
    if len(anomalies)>30:
        print("  ...",len(anomalies)-30,"more")

    print("="*80)
    print("DIAGNOSTIC COMPLETE")
    print("="*80)

if __name__=="__main__":
    main()
