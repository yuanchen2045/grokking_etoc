# Paper Experiments

This guide lists the runs, settings, and measurements behind the paper's
figures and Table 1. The package includes **44 distinct modulo-113 runs**
with their recorded trajectories.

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
44 distinct runs and identifies the manuscript snapshot by its checksum.
Packaged [provenance records](../src/grokking_etoc/data/)
record source and fixture checksums; loaders verify fixtures before returning
copied arrays. The three seed-6 example fixtures are subsets of the localization
cohort and add no distinct runs.

## Shared Settings

For these discrete tasks, `tokens` stores integer token IDs. In the paper's
vector notation, $x_i$ is the corresponding one-hot vector and
$\mathbf{x}=[x_1^\top;\ldots;x_S^\top]$ is the full input sequence.
The model implements $\operatorname{Embed}_t(x_i)$ by selecting the matching
row of its learned token-embedding table, then adds the positional embedding
to obtain $h_{i,0,t}(\mathbf{x})$. This lookup evaluates the one-hot linear
embedding without allocating one-hot arrays.

| Component | Setting |
|---|---|
| Inputs | $S=3$ token IDs `[a, b, 113]`; the last token is the readout position. |
| Tasks | Addition and copy use operands 0–112; multiplication uses 1–112. Targets are `(a+b) mod 113`, `a`, and `(a*b) mod 113` respectively; multiplication classes are stored with a zero-based offset. |
| Split | 30% training, 70% held out; data seed 0. Addition/copy use the Python-random permutation; multiplication uses the NumPy permutation. |
| Transformer | One pre-LayerNorm block, unmasked softmax attention, model width $d_{\mathrm{model}}=128$, $H=4$ heads of width $d_h=32$, and a 512-wide ReLU MLP. |
| Parameters | Float32, Gaussian fan-in initialization, zero linear biases, learned token/position embeddings; no final LayerNorm. |
| Training | Full-batch AdamW, learning rate 0.001, betas (0.9, 0.98), epsilon 1e-8, weight decay 1, no scheduler; cross entropy evaluated in float64. |
| Probes | $N=64$ fixed held-out inputs, probe seed 2026; probe identities/order stay fixed. |
| Query–Key ETOC $\Gamma_\ell^{QK}(t)$ | All $S=3$ token positions, temporal lag $\Delta=100$; local normalized commutators averaged over probes and heads. |
| Key–Key ETOC $\Gamma_\ell^{KK}(t)$ | Token representatives at operand positions 0 and 1; pooled linear 90th percentile $Q_{0.9}$ across ordered distinct-token pairs and heads. |
| Coherent scale | $\theta=\sqrt{d_h}=\sqrt{32}$ (`theta = sqrt(32)`) for each head. |

The [model](../examples/demo_model.py), [trainer](../examples/train_modular.py),
and [measurement definitions](method.md) give the implementation details.

## Result Definitions

For the reported figures and Table 1, `T_g` is the **first** of three consecutive
records with test accuracy at least 90%, spaced 100 steps apart. The third
record confirms the event. Copy runs serve as non-Grokking controls for
evaluating false warnings.

Localization fits each full ETOC prefix with two constant segment means,
minimizing squared error with at least ten finite observations per segment.
The earliest numerical tie wins; the change time is the first timestamp in
the right segment. The strict bracket at 10,000 steps is
$T^{KK}<T_g<T^{QK}$: addition **7/8**, multiplication **8/8**, total **15/16**.
Addition seed 4 falls outside the bracket. The
[localization guide](localization.md) explains these fixed-horizon fits and
the additional API for tracking interval stability during training.

The online rule detects changes in incoming KK measurements. Discard steps below
1,000, wait for ten retained observations, and fit a line to the latest five
samples. Require an absolute fitted endpoint change of at least **0.025**
at **two consecutive checks**. The first eligible check is step 1,900 and
the earliest possible warning is step 2,000. `T_w` records the first warning.

A successful warning satisfies `0 < T_g - T_w <= 2000`. The success rate uses
all 16 arithmetic runs; the false-warning rate uses the four copy controls.
For successful warnings, the table reports how many training steps elapse
before Grokking.

| Table 1 group | Successful warnings | Success rate | Median steps | Shortest steps | Longest steps | False-warning rate |
|---|---:|---:|---:|---:|---:|---:|
| Addition | 7/8 | 87.5% | 700 | 100 | 2,000 | — |
| Multiplication | 6/8 | 75.0% | 750 | 200 | 1,800 | — |
| Arithmetic total | 13/16 | 81.25% | 700 | 100 | 2,000 | — |
| Copy controls | — | — | — | — | — | 0/4 (0%) |

See [online prediction](online_prediction.md)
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
online cohort.

## Training from Scratch

These commands launch full training runs using the paper architecture and
save new results under distinct output directories:

```bash
python examples/train_modular.py --tasks addition multiplication copy --seeds 0 1 2 3 4 5 6 7 --output artifacts/localization_training
python examples/train_modular.py --tasks addition multiplication --seeds 12 13 14 15 16 17 18 19 --output artifacts/prediction_training
python examples/train_modular.py --tasks copy --seeds 12 13 14 15 --output artifacts/prediction_training
```

Defaults are modulus 113, 20,000 steps, and a 100-step recording cadence.
The trainer records configuration and source hashes with each run.

## Manuscript and Replay Conventions

The replay follows the saved result code. Two details differ from the text of
`yuan_kernel (32).pdf` and the later `yuan_kernel (22).zip` source:

| Item | Draft text | Convention behind the packaged results |
|---|---|---|
| Online cohort, Section 5.4 | 14 addition + 14 multiplication + 8 copy runs | 8 addition + 8 multiplication + 4 copy runs, matching Table 1. |
| Grokking time, Definition 4.1 | First test-accuracy crossing of 90% | First of three consecutive observations at or above 90%. |
