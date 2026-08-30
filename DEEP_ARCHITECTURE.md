# V4 DEEP Adaptive Solver Architecture

```text
ARC task
  │
  ├─ Static task analyzer
  │
  ├─ Symbolic FAST
  │
  └─ QLoRA cheap/original
          │
          ▼
     Initial Meta-Routers
       ├─ P(Symbolic FAST correct)
       ├─ P(QLoRA cheap correct)
       ├─ P(Symbolic DEEP gain)
       └─ P(Full D4 gain)
          │
       ┌──┴───────────────┐
       ▼                  ▼
 Symbolic DEEP         Full D4
       │                  │
       ▼                  │
 P(Symbolic ULTRA gain)   │
       │                  │
   optional ULTRA         │
       └────────┬─────────┘
                ▼
          Color-gain Router
                │
            optional Color
                │
                ▼
          Candidate pool/rank
```

### Leakage policy

A router deciding whether to execute a stage cannot consume evidence generated
by that stage.

- `symbolic_deep_gain`: no `symbolic_deep_*`
- `symbolic_ultra_gain`: may consume `symbolic_deep_*`, never `symbolic_ultra_*`
- `d4_gain`: no `qlora_d4_*`
- `color_gain`: may consume D4/deep/ultra, never `qlora_color_*`

### Meta model competition

The trainer compares:

- balanced Logistic Regression
- Random Forest
- Extra Trees
- HistGradientBoosting shallow/deep
- MLP 128→64→32
- optional XGBoost
- optional LightGBM
- optional CatBoost
- soft-vote top-3 ensemble

Probability calibration:
- raw
- Platt
- isotonic

Threshold tuning uses DEV only. TEST is report-only.
