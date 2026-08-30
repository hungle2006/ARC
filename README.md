# ARC_DEEP FINAL V5 SAFE
## An Adaptive Hybrid Reasoning System for ARC-AGI-2 on Kaggle

## 1. Project Overview

ARC_DEEP FINAL V5 SAFE is an adaptive hybrid reasoning system designed for the ARC-AGI-2 setting on Kaggle. The system is not built around a single solver. Instead, it combines neural reasoning, symbolic program synthesis, transformation-based test-time augmentation, learned routing, candidate ranking, and strict submission validation into one end-to-end inference pipeline.

The main design assumption is that ARC tasks are heterogeneous. Some tasks can be solved by a short deterministic symbolic rule, while others require broader search, geometric transformations, color reasoning, or a language model capable of proposing a novel transformation. Therefore, forcing every task through the same expensive inference path is both computationally inefficient and scientifically weak. ARC_DEEP addresses this by first collecting inexpensive evidence, then using a Meta-Router to decide which costly reasoning stages are worth executing.

The final pipeline is implemented in `ARC_FINAL_V5_SAFE_L4x4.py` and is designed primarily for four NVIDIA L4 GPUs on Kaggle. It uses task-level sharding so that each GPU independently solves a subset of ARC tasks, after which the partial results are merged and validated before the final submission is written.

---

## 2. Problem Motivation

The Abstraction and Reasoning Corpus requires a system to infer a latent transformation from a small number of input-output demonstrations and apply that transformation to unseen test grids. The difficulty is not only the small amount of supervision, but also the diversity of transformations that may appear. A task may depend on geometry, counting, object extraction, recoloring, symmetry, movement, composition, or combinations of several concepts.

A purely neural approach has strong flexibility but may generate invalid or weakly grounded outputs. A purely symbolic approach is auditable and exact when the correct program exists in its search space, but its search cost grows rapidly with program depth. A fixed augmentation strategy can improve robustness, but it also multiplies inference cost. For these reasons, the project adopts a hybrid architecture in which different reasoning families support one another.

The central argument of the system is therefore:

> **ARC should be solved as an adaptive allocation problem, not only as a prediction problem.**

The solver must determine not only *what output grid is correct*, but also *which reasoning mechanism is most justified for a particular task*.

---

## 3. System Architecture

The inference flow can be summarized as follows:

```text
ARC Task
   │
   ├── Static Task Analysis
   │
   ├── Symbolic FAST Search
   │
   └── Cheap QLoRA Inference
            │
            ▼
       Meta-Router V4
       ├── P(Symbolic FAST correct)
       ├── P(QLoRA cheap correct)
       ├── P(Symbolic DEEP gain)
       └── P(D4 gain)
            │
       ┌────┴───────────────┐
       ▼                    ▼
 Symbolic DEEP          D4 QLoRA Views
       │                    │
       ▼                    │
 Optional ULTRA             │
       │                    │
       └──────────┬─────────┘
                  ▼
          Optional Color Views
                  │
                  ▼
            Candidate Pool
                  │
                  ▼
       Shape-aware Candidate Ranking
                  │
                  ▼
        attempt_1 / attempt_2
                  │
                  ▼
      Strict Submission Validation
                  │
                  ▼
           submission.json
```

This architecture reflects a cost-aware hierarchy. FAST symbolic search and cheap neural inference are relatively inexpensive and provide early evidence. DEEP search, D4 inference, color permutations, and ULTRA symbolic search are activated only when the routing policy predicts that the expected gain justifies their cost.

---

## 4. Neural Reasoning Branch: Qwen3-4B + QLoRA

The neural branch uses **Qwen3-4B-Thinking-2507** together with a frozen PEFT/QLoRA adapter. Its role is to infer ARC transformations from demonstrations and generate a candidate output grid.

The final solver supports three model loading modes:

```text
auto
4bit
bf16
```

The `auto` mode attempts NF4 4-bit quantization when a compatible bitsandbytes installation is available. Otherwise, the system can fall back to BF16/FP16 loading. The V5 pipeline defaults to BF16 for the final 4×L4 environment because this configuration avoids dependency failures while remaining feasible on the target hardware.

The neural solver is deliberately treated as one candidate-generating family rather than as an unquestioned final authority. This is important because ARC outputs are discrete grids: a fluent reasoning trace is not sufficient unless the generated grid has the correct shape, values, and transformation semantics.

To improve robustness, V5 includes a grid parser capable of handling compact rows, spaced numeric rows, Python-like lists, and JSON-style grids. It also detects suspicious truncation or parsing failures and can retry generation with a larger decoding budget.

---

## 5. Symbolic Program Synthesis

The symbolic branch is implemented in `arc_program_synthesis_DEEP_COMPLETE.py`. It represents ARC transformations as typed programs constructed from a domain-specific language (DSL).

The DSL includes typed values such as:

| Type | Meaning |
|---|---|
| `Grid` | ARC grid |
| `Objects` | extracted object collection |
| `Object` | a selected object |
| `Box` | bounding box |
| `Mask` | Boolean spatial mask |
| `Int` | count or size value |

The type system is important because it prevents many invalid compositions before they enter the search beam.

### 5.1 Transformation Families

The program library contains operations for:

- geometry: rotation, reflection, transpose;
- connected-component extraction;
- object selection by size, location, density, or color;
- cropping and bounding boxes;
- recoloring and color normalization;
- Boolean masks and painting;
- overlays, differences, intersections, and XOR operations;
- translation and object movement;
- repetition, tiling, horizontal and vertical concatenation;
- line connection and boundary extension;
- symmetry completion;
- morphology such as hole filling, outline, dilation, and erosion;
- counting and constructive output generation.

An example symbolic hypothesis is:

```text
ConstructRow[5](
    CountObjects(
        ComponentsColor4(Input)
    )
)
```

The symbolic engine does not accept a program because it looks plausible. A candidate program must be executed against the available training demonstrations and is evaluated by exact or partial agreement with the demonstration outputs.

### 5.2 Search Depths

The search is organized into progressively more expensive stages:

| Stage | Default max cost | Beam/type | Approx. max programs | Default time |
|---|---:|---:|---:|---:|
| FAST | 4 | 220 | 12k | 2 s |
| MEDIUM | 7 | 900 | 100k | 10 s |
| DEEP | 10 | 3200 | 450k | 35 s |
| ULTRA | 12 | 6500 | 1.2M | 90 s |

This hierarchy is one of the main reasons a Meta-Router is useful. Running ULTRA for every ARC task would waste large amounts of compute, while restricting every task to FAST would miss transformations requiring deeper compositions.

### 5.3 Search Pruning

The symbolic engine controls combinatorial growth using:

- typed composition;
- task-family priors;
- inferred parameter restrictions;
- program-cost ordering;
- pixel and structural similarity;
- output-shape evidence;
- semantic behavior hashing;
- syntactic canonicalization;
- family quotas;
- family-diverse beams;
- runtime and program-count budgets.

The engine also exposes confidence features such as the number of exact programs, unique predicted test outputs, candidate agreement, hypothesis entropy, program cost, complexity margin, and optional leave-one-out evidence. These quantities are later consumed by the routing system.

---

## 6. Meta-Router: Learning When Expensive Reasoning Is Useful

The Meta-Router is the component that converts the solver from a fixed ensemble into an adaptive system.

Training data for the router is generated by `build_meta_router_training_data_DEEP_V4.py`, primarily using ConceptARC tasks with known ground truth. For each task, the builder records static task features and the success or failure of different solver branches. The router can therefore learn patterns such as:

```text
Task family A
→ FAST symbolic search is usually sufficient.

Task family B
→ cheap QLoRA is uncertain but DEEP search often adds value.

Task family C
→ D4 transformed inference frequently recovers the correct answer.
```

The router trainer in `train_meta_router_DEEP_V4.py` compares several model families, including balanced Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting variants, an MLP, and optional gradient-boosting libraries when installed. It can also form a soft-voting ensemble from the strongest models.

Probability calibration is considered through raw probabilities, Platt scaling, and isotonic calibration. Decision thresholds are tuned using the development split, while the test split is reserved for reporting.

### Leakage Control

A key methodological safeguard is that a router deciding whether to execute a stage is not allowed to use evidence produced by that same stage.

For example:

```text
symbolic_deep_gain router
    cannot use symbolic_deep_* features

d4_gain router
    cannot use qlora_d4_* features

color_gain router
    may use earlier D4/DEEP evidence
    but cannot use qlora_color_* features
```

Without this rule, routing performance would be artificially optimistic because the model would be given information that would only exist after paying the cost of the stage it is supposedly deciding whether to run.

---

## 7. D4 and Color Transformations

ARC transformations are often equivariant under geometric or color changes. The system exploits this through controlled test-time transformations.

### 7.1 D4 Views

The D4 branch generates geometric variants using rotations and reflections. A transformed ARC task is solved by the neural model, and the predicted output is mapped back to the original coordinate system.

Agreement across D4 views provides two benefits:

1. additional candidate outputs when the original view fails;
2. confidence evidence when several transformed views independently support the same solution.

### 7.2 Color Views

Color permutations provide a second form of augmentation. They are especially useful when a model overfits to literal color indices rather than the structural role of colors.

Because both D4 and color inference multiply neural decoding cost, they are routed adaptively rather than always executed.

---

## 8. Candidate Pool and Final Ranking

Different branches may produce different grids. Therefore, the final task is not merely to execute solvers but to rank their candidate outputs.

`ARC_FINAL_V5_SAFE_L4x4.py` maintains a candidate pool and combines evidence from multiple reasoning families. The V5 ranking policy is intentionally conservative with symbolic candidates and gives substantial importance to:

- valid-grid checks;
- expected output-shape evidence;
- QLoRA confidence;
- D4 consensus;
- agreement across independent solver families;
- symbolic verification evidence;
- duplicate candidate support.

The system finally selects two candidate grids per ARC query:

```json
{
  "attempt_1": [[...]],
  "attempt_2": [[...]]
}
```

The presence of two attempts is valuable because ARC evaluation permits multiple proposed outputs and different solver families can fail in complementary ways.

---

## 9. Four-GPU Execution Strategy

The final pipeline targets **4 × NVIDIA L4** GPUs. Instead of using tensor parallelism for a single ARC task, the system uses independent task sharding.

Conceptually:

```text
ARC task list
   │
   ├── GPU 0 → subset of tasks
   ├── GPU 1 → subset of tasks
   ├── GPU 2 → subset of tasks
   └── GPU 3 → subset of tasks
            │
            ▼
       JSONL shard outputs
            │
            ▼
       deterministic merge
```

This design fits ARC well because tasks are independent. It also makes interrupted runs resume-safe: completed task/query records can be retained rather than recomputed.

---

## 10. V5 Submission Safety Layer

V5 adds an explicit safety layer around competition inference. These checks are not model improvements in the statistical sense; they protect correct inference from being invalidated by pipeline or submission errors.

The major safeguards include:

- hidden-test output is never seeded from the public `sample_submission.json`;
- Kaggle competition reruns force the runtime `test` split;
- stale `submission.json` is removed before inference;
- challenge content is fingerprinted so public/evaluation shards cannot be accidentally reused on hidden test;
- final submission writing is atomic;
- task IDs and test-query counts must exactly match the runtime challenge file;
- only `attempt_1` and `attempt_2` are accepted;
- grids must be rectangular, 1–30 cells per dimension, contain Python integers, and use colors 0–9.

The separate checker `check_submission_FINAL_V5.py` can also validate the produced submission explicitly before competition upload.

This engineering layer is important because a reasoning system with correct predictions can still receive a failed evaluation if stale files, incorrect task IDs, malformed grids, or public-test templates leak into the hidden rerun.

---

## 11. Repository Structure

```text
ARC_DEEP_FINAL_V5_SAFE/
└── ARC_DEEP/
    ├── ARC_FINAL_V5_SAFE_L4x4.py
    ├── arc_final_adaptive_pipeline_V4.py
    ├── arc_program_synthesis_DEEP_COMPLETE.py
    ├── adaptive_routing_policy_DEEP_V4.py
    ├── meta_router_runtime_DEEP_V4.py
    ├── build_meta_router_training_data_DEEP_V4.py
    ├── train_meta_router_DEEP_V4.py
    ├── benchmark_symbolic_DEEP_V4.py
    ├── diagnose_DEEP_V4.py
    ├── check_submission_FINAL_V5.py
    ├── test_DEEP_V4.py
    ├── test_FINAL_V5_integrity.py
    ├── run_DEEP_V4_pipeline.sh
    ├── run_FINAL_L4x4.sh
    ├── run_FINAL_V5_L4x4.sh
    ├── install_meta_router_offline.sh
    ├── requirements_meta_router.txt
    ├── DEEP_ARCHITECTURE.md
    ├── PROGRAM_LIBRARY_DEEP_V4.md
    ├── README_DEEP_V4.md
    ├── FINAL_PIPELINE_USAGE.md
    ├── FINAL_V5_USAGE.md
    ├── KAGGLE_RUN_FIXED.md
    ├── V4_4_TRANSFORMERS_COMPAT_FIX.md
    └── V4_MANIFEST.json
```

### Main File Responsibilities

| File | Role |
|---|---|
| `ARC_FINAL_V5_SAFE_L4x4.py` | final adaptive 4-GPU inference and V5 submission safety |
| `arc_program_synthesis_DEEP_COMPLETE.py` | typed symbolic DSL and FAST/MEDIUM/DEEP/ULTRA program search |
| `build_meta_router_training_data_DEEP_V4.py` | generate router training evidence from ConceptARC and solver branches |
| `train_meta_router_DEEP_V4.py` | train, calibrate, and select Meta-Router models |
| `meta_router_runtime_DEEP_V4.py` | load trained router artifacts for inference |
| `adaptive_routing_policy_DEEP_V4.py` | convert router probabilities into stage execution decisions |
| `check_submission_FINAL_V5.py` | final ARC submission structural validation |
| `diagnose_DEEP_V4.py` | environment and corpus preflight diagnostics |
| `test_FINAL_V5_integrity.py` | regression/integrity tests for the final safety layer |

---

## 12. Recommended Execution Workflow

### 12.1 Regression Test on Known Public Tasks

Before running the full evaluation, first test the final system on the previously used public tasks:

```bash
python ARC_FINAL_V5_SAFE_L4x4.py \
  --split evaluation \
  --task_ids 0934a4d8,36a08778,981571dc,aa4ec2a5 \
  --routing_mode quality \
  --load_mode bf16 \
  --num_gpus 4 \
  --score \
  --submission_path /kaggle/working/submission_regression4.json \
  --overwrite
```

This provides a regression check before spending compute on the full split.

### 12.2 Full Public Evaluation

```bash
python ARC_FINAL_V5_SAFE_L4x4.py \
  --split evaluation \
  --routing_mode quality \
  --load_mode bf16 \
  --num_gpus 4 \
  --score
```

The public evaluation output is intentionally separated from the competition submission file.

### 12.3 Hidden Test / Competition Submission

```bash
python ARC_FINAL_V5_SAFE_L4x4.py \
  --split test \
  --routing_mode quality \
  --load_mode bf16 \
  --num_gpus 4
```

Expected final output:

```text
/kaggle/working/submission.json
```

### 12.4 Final Structural Check

```bash
python check_submission_FINAL_V5.py \
  --challenge /kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json \
  --submission /kaggle/working/submission.json
```

---

## 13. Routing Modes

The final solver supports different computation policies.

### `quality`

Recommended default. It permits expensive branches when router evidence suggests they are useful and prioritizes final answer quality.

### `speed`

Reduces expensive reasoning and is useful for debugging, smoke tests, or compute-constrained experiments.

### `exhaustive`

Runs a broader set of solver stages and is mainly useful for ablation studies or diagnosing whether routing is suppressing potentially useful branches.

These modes allow the project to distinguish two separate research questions:

1. How strong are the available reasoning mechanisms when fully executed?
2. How effectively can the Meta-Router allocate those mechanisms under a compute budget?

---

## 14. Strengths of the Design

### 14.1 Complementary Reasoning Families

Neural and symbolic solvers fail differently. Combining them increases the chance that at least one branch captures the latent transformation.

### 14.2 Cost-Aware Adaptation

DEEP, ULTRA, D4, and color inference are expensive. The router attempts to reserve these resources for tasks with higher expected gain.

### 14.3 Symbolic Interpretability

When a symbolic program solves a task, the transformation can be inspected directly rather than inferred only from model logits or text generation.

### 14.4 Transformation Robustness

D4 and color views test whether the inferred rule is stable under geometric or palette changes.

### 14.5 Production-Safe Kaggle Execution

Resume-safe sharding, content fingerprints, atomic output writing, and strict submission validation reduce the risk of infrastructure mistakes during hidden reruns.

---

## 15. Limitations

The system also has important limitations.

First, symbolic search remains constrained by the DSL. A transformation that cannot be expressed by the available primitives cannot be recovered simply by increasing search depth.

Second, the Meta-Router depends on how representative its training tasks are. ConceptARC provides useful supervision for routing, but its distribution is not identical to ARC-AGI-2. Router probabilities should therefore be interpreted as decision aids rather than guaranteed task-family classifiers.

Third, D4 and color transformations increase inference cost and may generate correlated candidates rather than truly independent hypotheses.

Fourth, QLoRA performance is limited by the base model, fine-tuning data, prompt representation, decoding behavior, and the ability to parse a discrete grid reliably from generated text.

Finally, this repository contains the adaptive inference and routing infrastructure, but the external base-model files, trained QLoRA adapter, ConceptARC corpus, and trained Meta-Router artifacts must be available separately at runtime or discoverable under the expected Kaggle input paths.

---

## 16. Research Interpretation

The contribution of ARC_DEEP FINAL V5 SAFE is best understood as **system-level reasoning orchestration** rather than a single new neural architecture.

The pipeline separates ARC solving into three layers:

```text
Layer 1 — Hypothesis Generation
    QLoRA + Symbolic Search + D4 + Color

Layer 2 — Resource Allocation and Evidence Fusion
    Meta-Router + Adaptive Policy + Candidate Ranking

Layer 3 — Execution Reliability
    Multi-GPU sharding + Resume + Fingerprint + Submission Validation
```

This decomposition is useful because it allows each component to be evaluated independently. Researchers can ask whether QLoRA improves over the base model, whether DEEP symbolic search adds solutions beyond FAST, whether D4 creates genuine gains, whether the router predicts those gains accurately, and whether the final ranking converts candidate diversity into better ARC accuracy.

In other words, the architecture is designed not only to solve ARC tasks but also to make the sources of improvement measurable.

---

## 17. Conclusion

ARC_DEEP FINAL V5 SAFE implements a hybrid and adaptive approach to ARC-AGI reasoning. Rather than assuming that one solver family is universally optimal, it combines neural generation, symbolic verification, transformation-based augmentation, and learned routing under a common candidate-ranking framework.

Its core principle is that difficult reasoning benchmarks require both **strong hypotheses** and **intelligent control over how those hypotheses are produced and evaluated**. FAST symbolic search provides cheap deterministic structure, QLoRA contributes flexible learned reasoning, DEEP and ULTRA expand symbolic coverage, D4 and color transformations improve invariance, the Meta-Router allocates compute, and the V5 safety layer ensures that the resulting predictions are written correctly for Kaggle evaluation.

The final outcome is therefore not merely a QLoRA ARC model, but a complete ARC solving system whose reasoning stages, computational cost, candidate evidence, and submission behavior are explicitly organized and auditable.

