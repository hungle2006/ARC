# ARC_DEEP V4.2 FIXED

This package fixes the Kaggle failures observed in the V4 DEEP bundle.

## Fixed issues

1. `TopBottom2D/TopBottom2D7: expected 1-4 train demonstrations`
   - default validation no longer crashes on a valid labeled task only because
     its demo count is non-canonical.
   - use `--strict_official_layout` only if exact README counts are desired.

2. Four identical torchrun tracebacks
   - ConceptARC is preflight-validated once in the parent before launching GPUs.

3. Non-canonical repository revisions
   - loader can tolerate task/demo/test count variations while still validating
     every labeled ARC grid.
   - task-stratified split assigns every loaded task.

4. Accidental shell concatenation such as `deepfrom`
   - `run_DEEP_V4_pipeline.sh` uses Bash arrays and validates
     `SYMBOLIC_STAGE=deep|ultra`.

5. Training before a valid router dataset exists
   - trainer now gives a clear error if router_train/dev/test.csv are missing
     or empty.

6. Added `diagnose_DEEP_V4.py`
   - shows GPUs, file presence, ConceptARC task counts, train/test-count
     distributions, and non-canonical tasks before a long run.

## Recommended Kaggle commands

Assuming this folder is:

```text
/kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP
```

and ConceptARC is:

```text
/kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus
```

### Diagnose

```bash
python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/diagnose_DEEP_V4.py \
  --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus
```

### Functional tests

```bash
python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/test_DEEP_V4.py
```

### Smoke builder test

```bash
python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/build_meta_router_training_data_DEEP_V4.py \
  --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
  --symbolic_deep_stage deep \
  --max_instances 16 \
  --skip_color \
  --no_loo
```

### Full builder

```bash
python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/build_meta_router_training_data_DEEP_V4.py \
  --corpus_dir /kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
  --symbolic_deep_stage deep
```

### Train Meta-Router

```python
from pathlib import Path

runs = sorted(
    Path("/kaggle/working/conceptarc_meta_router_data").glob("run_*"),
    key=lambda p: p.stat().st_mtime,
)
RUN_DIR = str(runs[-1])
print(RUN_DIR)
```

```bash
python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/train_meta_router_DEEP_V4.py \
  --data_dir "$RUN_DIR" \
  --output_dir /kaggle/working/meta_router_deep_v4
```

### One-command full run

```bash
CORPUS_DIR=/kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
MODE=full \
SYMBOLIC_STAGE=deep \
bash /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/run_DEEP_V4_pipeline.sh
```

### One-command smoke

```bash
CORPUS_DIR=/kaggle/input/datasets/leminhhung0101/corpus/ConceptARC-main/corpus \
MODE=smoke \
SYMBOLIC_STAGE=deep \
bash /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/run_DEEP_V4_pipeline.sh
```


## V4.2: bitsandbytes-safe QLoRA loading

The builder now supports:

```text
--load_mode auto   # default
--load_mode 4bit
--load_mode bf16
```

`auto` uses NF4 only when compatible `bitsandbytes>=0.46.1` is available.
Otherwise it automatically loads the 4B base model in BF16/FP16 on each GPU.

For the Kaggle environment that produced:

```text
Using bitsandbytes 4-bit quantization requires bitsandbytes>=0.46.1
```

use either:

```bash
--load_mode auto
```

or explicitly:

```bash
--load_mode bf16
```

No internet/package installation is required for BF16 fallback.
