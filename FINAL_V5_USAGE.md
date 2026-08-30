# ARC FINAL V5 SAFE — Kaggle 4×L4

## 1) Regression on the four public evaluation tasks used previously

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/ARC_FINAL_V5_SAFE_L4x4.py \
  --split evaluation \
  --task_ids 0934a4d8,36a08778,981571dc,aa4ec2a5 \
  --routing_mode quality \
  --load_mode bf16 \
  --num_gpus 4 \
  --score \
  --submission_path /kaggle/working/submission_regression4.json \
  --overwrite
```

Use this first. Compare `arc_task_score_total` with the previous 2.5/4 result.

To A/B symbolic candidates without changing router evidence:

```text
--disable_symbolic_candidates
```

## 2) Full public evaluation

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/ARC_FINAL_V5_SAFE_L4x4.py \
  --split evaluation --routing_mode quality --load_mode bf16 --num_gpus 4 --score
```

V5 writes evaluation output to `/kaggle/working/submission_evaluation.json`, NOT `submission.json`.

## 3) Competition submission / hidden rerun

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/ARC_FINAL_V5_SAFE_L4x4.py \
  --split test --routing_mode quality --load_mode bf16 --num_gpus 4
```

Final file: `/kaggle/working/submission.json`.

During `KAGGLE_IS_COMPETITION_RERUN`, V5 forces `--split test`, ignores public `sample_submission.json`, fingerprints the actual runtime test tasks, removes stale `submission.json`, and writes the final JSON only after exact-ID/count/grid validation succeeds.

## 4) Optional final explicit checker

```python
!python /kaggle/input/datasets/leminhhung0101/arc-qlora/ARC_DEEP/check_submission_FINAL_V5.py \
  --challenge /kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json \
  --submission /kaggle/working/submission.json
```
