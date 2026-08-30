# V4.4 — Kaggle Qwen3 / Transformers compatibility

Observed error:

```text
TypeError: Qwen3ForCausalLM.__init__() got an unexpected keyword argument 'dtype'
```

Fix: all Qwen base-model loads now go through a compatibility helper that
tries `torch_dtype=model_dtype` first and uses `dtype=model_dtype` only as a
future-version fallback.

Recommended:

```bash
python arc_final_adaptive_pipeline_V4.py \
  --split evaluation \
  --routing_mode quality \
  --load_mode bf16 \
  --num_gpus 4 \
  --score
```
