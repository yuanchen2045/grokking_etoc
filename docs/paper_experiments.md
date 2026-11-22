# Paper Experiments

This manifest follows `yuan_kernel (32).pdf`, SHA-256
`75f6236f9f3bbc61d0c30e06c8ca0595223c5d01ef9304791f98a1dfe588024e`.
Its result cohorts contain **44 distinct runs**, all modulo 113. The packaged
records preserve measured trajectories; replay does not retrain models.

## Run Manifest

| Analysis | Task | Model seeds | Count | Recorded steps | Cadence |
|---|---|---|---:|---:|---:|
| Localization / horizon figures | Addition | 0–7 | 8 | 0–20,000 | 100 |
| Localization / horizon figures | Multiplication | 0–7 | 8 | 0–20,000 | 100 |
| Localization / horizon figures | Copy first operand | 0–7 | 8 | 0–20,000 | 100 |
| Online prediction / Table 1 | Addition | 12–19 | 8 | 0–20,000 | 100 |
| Online prediction / Table 1 | Multiplication | 12–19 | 8 | 0–20,000 | 100 |
| Online prediction / Table 1 | Copy first operand | 12–15 | 4 | 0–20,000 | 100 |

Each run has 201 records, including step 0. The paper's loss/ETOC panels use
0–10,000 steps; change-time refits use prefixes through 20,000 steps. The
fixed-horizon localization count uses the 16 arithmetic runs at 10,000 steps.
Copy runs provide controls and their own figures.

The [benchmark loaders](../src/grokking_etoc/benchmarks.py) expose the two
cohorts separately:

```python
from grokking_etoc.benchmarks import load_paper_runs, load_prediction_runs

localization_runs = load_paper_runs(include_controls=True)  # 24 runs
prediction_runs = load_prediction_runs()                   # 20 runs
```

`load_paper_runs()` without controls retains the 16 arithmetic runs. The
[release manifest](../src/grokking_etoc/data/paper_release.json) counts the
44 distinct runs. Packaged [provenance records](../src/grokking_etoc/data/)
record source and fixture checksums; loaders verify fixtures before returning
copied arrays. The three seed-6 example fixtures are subsets of the localization
cohort and add no distinct runs.

## Shared Settings

| Component | Setting |
|---|---|
| Inputs | Three tokens `[a, b, 113]`; the last token is the readout position. |
| Tasks | Addition and copy use operands 0–112; multiplication uses 1–112. Targets are `(a+b) mod 113`, `a`, and `(a*b) mod 113` respectively; multiplication classes are stored with a zero-based offset. |
| Split | 30% training, 70% held out; data seed 0. Addition/copy use the Python-random permutation; multiplication uses the NumPy permutation. |
| Transformer | One pre-LayerNorm block, unmasked softmax attention, model width 128, four heads of width 32, and a 512-wide ReLU MLP. |
| Parameters | Float32, Gaussian fan-in initialization, zero linear biases, learned token/position embeddings; no final LayerNorm. |
| Training | Full-batch AdamW, learning rate 0.001, betas (0.9, 0.98), epsilon 1e-8, weight decay 1, no scheduler; cross entropy evaluated in float64. |
| Probes | 64 fixed held-out inputs, probe seed 2026; probe identities/order stay fixed. |
| Query–Key ETOC | All three token positions, temporal lag 100; local normalized commutators averaged over probes and heads. |
| Key–Key ETOC | Token representatives at operand positions 0 and 1; pooled linear 90th percentile across ordered distinct-token pairs and heads. |
| Coherent scale | `theta = sqrt(32)` for each head. |

The [model](../examples/demo_model.py), [trainer](../examples/train_modular.py),
and [measurement definitions](method.md) give the implementation details.

## Result Definitions

For the reported figures and Table 1, `T_g` is the **first** of three consecutive
records with test accuracy at least 90%, spaced 100 steps apart. The third
record confirms the event. Copy runs are predefined controls; their early
accuracy crossing alone does not establish delayed generalization.

Localization fits each full ETOC prefix with two constant segment means,
minimizing squared error with at least ten finite observations per segment.
The earliest numerical tie wins; the change time is the first timestamp in
the right segment. The strict bracket at 10,000 steps is
`T_KK < T_g < T_QK`: addition **7/8**, multiplication **8/8**, total **15/16**.
Addition seed 4 remains the exception. These counts use the original fits;
the optional stable-interval API is a separate analysis.

The online rule uses only incoming KK measurements. Discard steps below
1,000, wait for ten retained observations, and fit a line to the latest five
samples. Require an absolute fitted endpoint change of at least **0.025**
at **two consecutive checks**. The first eligible check is step 1,900 and
the earliest possible warning is step 2,000. `T_w` is the actual first warning
issuance, preserved even if later warnings could score better. No QK values,
accuracy values, or timing regression enter this rule.

A successful warning satisfies `0 < T_g - T_w <= 2000`. Lead statistics below
include successful warnings only. All 16 arithmetic events and four copy
controls remain in their denominators.

| Table 1 group | Successful warnings | Success rate | Median lead | Minimum lead | Maximum lead | Copy warnings |
|---|---:|---:|---:|---:|---:|---:|
| Addition | 7/8 | 87.5% | 700 | 100 | 2,000 | — |
| Multiplication | 6/8 | 75.0% | 750 | 200 | 1,800 | — |
| Arithmetic total | 13/16 | 81.25% | 700 | 100 | 2,000 | — |
| Copy controls | — | — | — | — | — | 0/4 |

All lead times are training steps. See [online prediction](online_prediction.md)
for configuration, output fields, and chronological replay.

## Reproduce Saved Results

```bash
python -m grokking_etoc.check_paper --horizon 10000
python -m grokking_etoc.check_prediction --output artifacts/prediction
python examples/export_figures.py --task addition --output artifacts/addition
python examples/export_figures.py --task multiplication --output artifacts/multiplication
python examples/export_figures.py --task copy --output artifacts/copy
```

Each figure command loads eight seeds of its selected localization task,
showing loss/ETOC panels through 10,000 and horizon refits through 20,000.
The prediction command exports per-run and summary CSV/JSON from the 20-run
online cohort. These commands reuse measured records and the frozen rule.

## Training from Scratch

These commands launch full training runs using the paper architecture and
save new results under distinct output directories:

```bash
python examples/train_modular.py --tasks addition multiplication copy --seeds 0 1 2 3 4 5 6 7 --output artifacts/localization_training
python examples/train_modular.py --tasks addition multiplication --seeds 12 13 14 15 16 17 18 19 --output artifacts/prediction_training
python examples/train_modular.py --tasks copy --seeds 12 13 14 15 --output artifacts/prediction_training
```

Defaults are modulus 113, 20,000 steps, and a 100-step recording cadence.
The trainer records configuration and source hashes with each run. A newly
trained trajectory is a reproduction attempt; bundled results retain their
original source provenance.

## Draft Alignment

The supplied draft has four discrepancies with the sources used for its results:

- Section 5.4 Data still gives 14 addition, 14 multiplication, and eight copy
  runs. Table 1's actual online cohort is **8 + 8 + 4**.
- Definition 4.1 says first single 90% crossing; figure/result code uses the
  first of **three consecutive** qualifying records. Keeping the same warnings
  and using a single crossing gives **12/16**, with addition seed 18's `T_g`
  changing from 3,000 to 2,800 and multiplication seed 12's from 3,200 to 3,000.
- The online implementation's **ten retained observation warmup** is absent
  from the prose; it makes step 1,900 the first eligible slope check.
- Definition 4.5 omits the implementation's **ten samples per split segment**.

This documentation exposes those differences and reproduces the result code;
it does not silently revise the draft or redefine its outcomes.

## Scope

The evidence covers one-layer Transformers, these modulo-113 tasks and seeds,
and a 100-step observation cadence. Copy controls measure false warnings on
that specified task. Localization is a retrospective bracket, and a warning's
slope score is a change magnitude rather than a calibrated probability.
The [numerical checks](method.md#numerical-evaluation) diagnose floating-point
resolution; they are not certified error bounds or a general prediction theorem.
