# Kaggle quick start — V4.1 FIXED

Use the FIXED folder as one complete unit. Do not copy only the builder because
it imports the sibling symbolic engine.

## Your current paths

```text
ARC_DEEP:
  /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP

ConceptARC:
  /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus
```

## Cell 1 — diagnose

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/diagnose_DEEP_V4.py \
    --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus
```

The important line is allowed to look like:

```text
TopBottom2D7 ... train=5
```

In V4.1 FIXED this is a warning, not a crash.

## Cell 2 — test DSL

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/test_DEEP_V4.py
```

Expected ending:

```text
ALL V4 DEEP TESTS PASSED
```

## Cell 3 — 16-instance smoke

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/build_meta_router_training_data_DEEP_V4.py \
    --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
    --symbolic_deep_stage deep \
    --max_instances 16 \
    --skip_color \
    --no_loo
```

Do not train the Meta-Router from this 16-row smoke subset. It is only to
verify corpus/model/adapter/GPU execution.

## Cell 4 — full data

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/build_meta_router_training_data_DEEP_V4.py \
    --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
    --symbolic_deep_stage deep
```

## Cell 5 — train router

```python
from pathlib import Path

runs = sorted(
    Path("/kaggle/working/conceptarc_meta_router_data").glob("run_*"),
    key=lambda p: p.stat().st_mtime,
)
assert runs, "No run_* found. Build router data first."
RUN_DIR = str(runs[-1])
print(RUN_DIR)
```

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/train_meta_router_DEEP_V4.py \
    --data_dir "$RUN_DIR" \
    --output_dir /kaggle/working/meta_router_deep_v4
```

## Full one-command pipeline

```python
!CORPUS_DIR=/kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
 MODE=full \
 SYMBOLIC_STAGE=deep \
 bash /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/run_DEEP_V4_pipeline.sh
```

The shell script validates `SYMBOLIC_STAGE`, so a malformed value such as
`deepfrom` stops immediately with a clear message.


## If Kaggle reports bitsandbytes>=0.46.1 is required

V4.2 fixes this in code. Run the smoke test explicitly in BF16:

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/build_meta_router_training_data_DEEP_V4.py \
    --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
    --symbolic_deep_stage deep \
    --load_mode bf16 \
    --max_instances 16 \
    --skip_color \
    --no_loo
```

Or keep the default:

```text
--load_mode auto
```

which selects 4-bit only if the installed bitsandbytes is compatible.
