# FINAL L4x4 pipeline

## Test / competition submission

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/arc_final_adaptive_pipeline_V4.py \
    --split test \
    --routing_mode quality \
    --load_mode bf16 \
    --num_gpus 4
```

Output:

```text
/kaggle/working/submission.json
/kaggle/working/arc_final_adaptive_v4/run_<id>/routing_audit.jsonl
/kaggle/working/arc_final_adaptive_v4/run_<id>/run_summary.json
```

## Public evaluation benchmark

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/arc_final_adaptive_pipeline_V4.py \
    --split evaluation \
    --routing_mode quality \
    --load_mode bf16 \
    --num_gpus 4 \
    --score
```

## Fast mode

```text
--routing_mode speed
```

## Exhaustive mode

```text
--routing_mode exhaustive
```

The default `quality` mode is recommended first.
