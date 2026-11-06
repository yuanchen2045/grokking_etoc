# Grokking ETOC

Grokking ETOC measures changes in one-layer Transformer attention. It provides
two workflows: locate Grokking using stable ETOC change times, or issue an
online warning from incoming Key–Key ETOC measurements.

Localization checks the ordering:

```text
Key–Key Change Time < Grokking Time < Query–Key Change Time
```

The library updates both change-time estimates during training. Once the
estimates remain stable and the Query–Key time exceeds the Key–Key time, it
confirms their interval and checks whether the observed Grokking time falls
inside.

Localization and prediction have separate roles:

| Function | Input and Output | Status |
|---|---|---|
| Stable Localization | Stable ETOC change times and an observed Grokking time → interval membership | Available |
| Online Prediction | Incoming KK values → warning time and future interval | Available as an initial slope-based method |

Keep your model and training loop. The library fits into four steps:

1. [Capture queries and keys](#collect-etocs-from-your-transformer) from fixed inputs during training.
2. Record ETOCs together with the losses and accuracies from your evaluation code.
3. [Locate Grokking](#read-the-localization-result) or enable [online warnings](#online-prediction).
4. [Export the figures](#export-figures) to inspect losses, ETOCs and change-time histories.

For measurements you already have, start with [Analyze Your Own Signals](#analyze-your-own-signals).

## Installation

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -e .
```

Include PyTorch and plotting for model capture and figures:

```bash
python -m pip install -e ".[torch,plots]"
```

To try the figure export on the eight recorded addition runs:

```bash
python examples/export_figures.py --task addition --output artifacts/addition
```

This produces three separate PDFs from bundled measurements without training.

## Try the Stability Workflow

The package includes all sixteen original arithmetic traces. Run:

```bash
python -m grokking_etoc.check_stability
```

The command follows each saved run to its last available observation. It
records the first confirmed interval, later changes, and the currently active
interval. Its default stability rule requires:

1. Twenty consecutive observations with valid KK and QK change-time estimates.
2. A range of at most two observation intervals for each estimate.
3. QK change time greater than KK change time throughout that window.

With observations 100 steps apart, the default window spans 1,900 steps
and permits a 200-step range in each estimate. Use `--window` to adjust
persistence and `--tolerance-intervals` to adjust the permitted range.

The command saves `artifacts/paper_stability_w20.csv` and `.json`. The CSV
summarizes each seed; the JSON retains every confirmed episode and its closure.

To extend the default window from 20 to 30 observations:

```bash
python -m grokking_etoc.check_stability --window 30
```

The output retains the earliest confirmed interval as `first` and the active
interval as `current`. See [Read the Localization Result](#read-the-localization-result)
to interpret their bounds and statuses.

## Analyze Your Own Signals

For a run with an independently measured Grokking time of 6,500, provide
that reference together with the recorded steps and ETOC measurements:

```python
from grokking_etoc import StabilityConfig, locate_stable_grokking

result = locate_stable_grokking(
    steps, kk_signal, qk_signal,
    config=StabilityConfig(),  # Window 20; use window=30 for longer persistence.
    grokking_time=6500,
)
print(result["current"])  # Latest active stable interval, or None
print(result["status"])  # "inside", "outside", or "unresolved"
```

Align the arrays on one training-step axis, using `None` or `NaN` for missing
ETOC measurements. To inspect the state at an earlier step, pass that step
through `until`.

Alternatively, let a declared accuracy criterion supply the reference:

```python
result = locate_stable_grokking(
    steps, kk_signal, qk_signal,
    test_accuracy=test_accuracy,
    accuracy_threshold=0.90,
    accuracy_count=3,
    accuracy_cadence=100,
)
```

This criterion confirms the reference after three consecutive observations
reach 90% test accuracy, then assigns the first of those observations as the
Grokking time. Supply accuracy as fractions in [0,1]. For accuracy recorded
on another schedule, pass its `accuracy_steps` and `accuracy_cadence`.

The comparison uses either your supplied `grokking_time` or this accuracy
reference alongside the interval selected from ETOC history. Choose the
reference according to your task's definition of Grokking.

## Collect ETOCs from Your Transformer

The model handles its own embedding. Text tokens, image patches, and continuous
sequences use the same interface: return the actual queries and keys that
enter attention scores, including positional transformations.

Each array has shape `[probe, head, token, head_dim]`, where a probe is one fixed
input example. Query and key arrays share these axes. Keep probe order, selected
positions, coordinate order, and head correspondence fixed throughout training.

The workflow is:

1. Choose fixed probe inputs and an observation interval.
2. Capture queries and keys before training and at each observation.
3. Record task metrics alongside the ETOCs at each observation.
4. Call `localize_stable` to compare the current interval with your available
   Grokking reference. Save the history to inspect subsequent changes.

```python
from grokking_etoc import ETOCMonitor, capture_qk


def extract_qk(model, inputs):
    # Adapt this call to your model's query/key interface.
    predictions, q, k = model(inputs, return_qk=True)
    return q, k


def track_training(model, probe_inputs, train_step, evaluate, total_steps, every=100):
    monitor = ETOCMonitor(lag=every)

    def observe(step):
        q, k = capture_qk(model, probe_inputs, extract_qk)
        monitor.observe(step, q, k, metrics=evaluate())

    observe(0)
    for step in range(1, total_steps + 1):
        model.train()
        train_step()
        if step % every == 0:
            observe(step)

    monitor.save("artifacts/monitor.json")
    return monitor
```

Implement `train_step()` with your optimizer update and `extract_qk()` with
your model's query/key interface. Place the fixed probe inputs on the model's
device. Your `evaluate()` function measures the current model in evaluation
mode without gradients and returns scalar `train_loss` and `test_loss`, plus
`train_accuracy` and `test_accuracy` when available. Convert PyTorch values
with `.item()`; accuracies are fractions
in [0,1]. The monitor stores these metrics for plotting; ETOC fits and online
warnings use only the query/key measurements.

For a complete run, use your training budget and observation interval, then
check the current interval:

```python
import json

monitor = track_training(
    model, probe_inputs, train_step, evaluate,
    total_steps=training_budget, every=observation_interval,
)
result = monitor.localize_stable(grokking_time=6500)

with open("artifacts/localization.json", "w", encoding="utf-8") as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
```

Call `localize_stable()` on the returned monitor or after each observation
in your training loop. It accepts the same reference arguments as
`locate_stable_grokking()`. Configure persistence when creating the monitor
through `ETOCMonitor(stability_config=StabilityConfig(...))`.

### Key Comparisons and Dimensions

For continuous or context-dependent keys, the default measurement compares
fixed pairs from different probes at matching token positions. It samples
at most 4,096 unordered pairs, includes both directions in each head, and
takes the pooled 90th percentile. Select positions through `kk_positions`
or supply explicit endpoint pairs:

```python
monitor = ETOCMonitor(
    lag=100,
    key_pairs=[
        [[0, 0], [1, 0]],
        [[0, 1], [1, 1]],
    ],
)
```

An endpoint is `[probe_index, token_position]`. The default needs two or more
probes; explicit pairs also support within-sequence comparisons.
`max_key_pairs` and `pair_seed` control the default sample.

The paper instead compares one key per unique token at each selected
position. This requires repeated occurrences of a token to yield the same
key. To reproduce those comparisons, use:

```python
monitor = ETOCMonitor(
    probe_tokens,
    kk_mode="token_representatives",
    kk_positions=(0, 1),
    lag=100,
)
```

For any positive head count, the monitor handles an odd `head_dim` by appending
one zero coordinate to the diagnostic inputs while retaining
`theta=sqrt(original_head_dim)`.
For padded inputs, select positions valid in every probe or prepare a fixed
valid selection in the extractor. `query_positions` and `key_positions`
select the Query–Key projector mixtures; all positions enter by default.

## Read the Localization Result

Use these fields to read an interval's bounds and status. The
[output guide](docs/library_output.md) walks through an actual result and
compares windows 20 and 30.

| Field | Meaning |
|---|---|
| `observed_at` | Latest ETOC observation included |
| `kk.time`, `qk.time` | Original two-mean change-time estimates |
| `stability_status` | `waiting`, `stable`, or `unstable` when an episode closes |
| `first` | Earliest confirmed episode, retaining its original bounds |
| `current` | Active stable episode with its latest bounds, or `None` |
| `episodes` | Every confirmed interval and its later closure, if any |
| `grokking_time` | Available supplied or accuracy-derived reference |
| `inside_interval` | `True`, `False`, or `None` when unresolved |
| `status` | Current interval: `inside`, `outside`, or `unresolved` |
| `reason` | Why the comparison receives that status |
| `reference` | Reference source, confirmation time, and accuracy settings |

The status records strict interval membership: equality with either endpoint
counts as `outside`. Reversed bounds prevent confirmation, while a missing
stable interval or reference gives `unresolved`.

To inspect the two bounds and the time when the library confirms them:

```python
for name in ("first", "current"):
    interval = result[name]
    if interval is None:
        print(name, "No confirmed interval" if name == "first" else "No active interval")
    else:
        print(name, {
            "KK": interval["interval"][0],
            "QK": interval["interval"][1],
            "Tg": result["reference"]["time"],
            "confirmed_at": interval["confirmed_at"],
            "status": interval["status"],
        })
```

Each change-time fit needs ten finite measurements on both sides of its
split, so the estimated change time precedes the time when the fit becomes
available. Confirmation then requires persistent estimates with KK before QK.

To detect drift after confirmation, the tracker measures estimate ranges
from the start of the episode's qualifying window. It closes the episode
when a range exceeds the tolerance, ordering breaks, or measurements are
missing. A sampling gap also restarts the persistence check.

The `first` record retains the original bounds of the earliest confirmed
episode. Its `status` compares those bounds with the reference available now,
while `at_confirmation` preserves the comparison at the time of confirmation.

## Recorded-Run Results

With the default window 20, the **first** confirmed interval contains the
reference in **13/16 original arithmetic runs**. Two first intervals miss it,
and one run has no confirmation. Across all recorded episodes, **15/16** runs
have an interval containing the reference. At the last observation, nine
runs have an active interval containing it, and seven have no active interval.

The [stability guide](docs/stable_localization.md) gives the complete rule,
all-seed results, and the predeclared sensitivity checks. The original
fixed-horizon analysis remains available for reproducing the paper's **15/16
at 10,000 steps** and **10/16 at 20,000 steps**:

```bash
python -m grokking_etoc.check_paper --horizon 10000
python -m grokking_etoc.check_paper --horizon 20000
```

The [original localization guide](docs/localization.md) defines these
fixed-horizon comparisons and records their per-seed results.

The [modulo97 and modulo127 experiments](docs/moduli_transfer.md) add eight
runs with delayed generalization. With window 20, the first confirmed
interval contains the reference in seven runs; one run has no confirmation
within 20k steps. Window 30 confirms six correct first intervals and leaves
two runs unconfirmed. All four modulo127 runs succeed under windows 10, 20
and 30.


## More Examples

```bash
python examples/replay_trace.py --task addition --until 10000 --plot
python examples/train_continuous.py --steps 2 --output artifacts/continuous.json
```

The first command plots and localizes a saved seed-6 run. The second runs
two CPU updates on continuous sequence regression to demonstrate measurement
with three heads and five dimensions per head.

To train on another modulus and save learning curves, q/k histories, ETOCs
and interval reports, use the modular training example. Add `--device cpu`
if you want to run it on the CPU:

```bash
python examples/train_modular.py --modulus 97 --tasks addition multiplication --seeds 0 1 --steps 20000
```

The example evaluates stability windows 10, 20 and 30 over the requested
training steps and saves the results to `artifacts/modular`.

## Export Figures

After recording losses with the monitor, export the run:

```python
from grokking_etoc import export_figures

paths = export_figures(monitor.to_trace(), "artifacts/figures")
```

| PDF | Contents |
|---|---|
| `query_key.pdf` | Training/test loss above Query–Key ETOC, with change-time and Grokking references. |
| `key_key.pdf` | Training/test loss above Key–Key ETOC, with the same reference convention. |
| `horizon.pdf` | Both fitted change times as the available training history grows. |

The Horizon plot refits each observed prefix using the same two-mean estimator
as the monitor. Stable-interval decisions remain in the localization report.
For the Grokking reference, the default uses three consecutive test accuracies
of at least 90%, sampled 100 steps apart. Set `accuracy_cadence` to your
measurement interval, or supply your task's reference through `grokking_times`.
Without a reference or test accuracy, the figures omit the Grokking line.

Pass several runs as a mapping to place them in one figure set:

```python
from grokking_etoc import load_trace

runs = {
    "Seed 0": load_trace("runs/seed0/monitor.json"),
    "Seed 1": load_trace("runs/seed1/monitor.json"),
}
paths = export_figures(runs, "artifacts/figures", accuracy_cadence=100)
```

Each run keeps its own panels, with one shared legend above the figure.
`load_trace` reads monitor JSON, metrics CSV or NPZ arrays. Existing paper
records with `train_ce` and `test_ce` also work. The [figure guide](docs/experiment_workflow.md)
shows the array format, reference settings and file-based commands.

## Online Prediction

`OnlineGrokkingPredictor` detects rapid changes in incoming KK measurements.
It skips the first ten sampling intervals, accumulates a warmup history,
then checks the slope over the last five KK values. Two consecutive
qualifying slopes trigger a warning about the following training interval.

```python
from grokking_etoc import OnlineGrokkingPredictor

predictor = OnlineGrokkingPredictor()

def observe_kk(step, kk_value):
    state = predictor.update(step, kk_value)
    if state["new_warning"]:
        print(state["warning"])
    return state
```

Call `observe_kk` once per measurement and use `new_warning` to respond when
the first warning appears. Its `issued_at` and `expires_at` define the
forecast interval, which spans 2,000 steps at a sampling cadence of 100 steps.

To collect ETOCs and predict in the same training loop, enable the rule on
the monitor:

```python
from grokking_etoc import ETOCMonitor, PredictionConfig

monitor = ETOCMonitor(lag=100, prediction_config=PredictionConfig())
# After capturing your current query/key arrays:
state = monitor.observe(step, q, k)
prediction = state["prediction"]
```

Try the complete saved-stream example without training:

```bash
python examples/predict_online.py --task addition
python examples/predict_online.py --task copy --output artifacts/copy_prediction.json
```

The [prediction guide](docs/online_prediction.md) explains the training loop,
configuration, warning states, output fields and replay examples.

Evaluation on recorded runs separates development from validation. The
selected configuration produces no warnings on eight copy controls and
detects 4/8 original validation events and 6/8 modulo97/127 events within
2,000 steps. The predeclared 5,000-step comparison gives 7/8 and 8/8,
respectively. See the [benchmark report](docs/online_prediction_burnin.md)
for per-run outcomes and comparisons with elapsed-time baselines.

## Limitations

The current framework and experimental validation focus on **one-layer
Transformers**. Extending the interpretation across interacting layers
requires a corresponding definition and evaluation.

## Method, Data, and Tests

The [method guide](docs/method.md) defines the coherent-state measurements
and numerical conventions. The [paper benchmark provenance](src/grokking_etoc/data/paper_benchmark_provenance.json)
records the sixteen traces, original sources, and checksums. The
[seed-6 provenance](src/grokking_etoc/data/provenance.json) covers the older
addition, multiplication, and copy examples.

```bash
python -m unittest discover -s tests -v
```

Tests cover formulas, odd dimensions, key-pair selection, original-fit
compatibility, stable episodes and later drift, reference cutoff handling,
step-unit rescaling, and independence from accuracy in interval selection.
PyTorch integration tests use the optional `torch` extra. Workspace-only
comparisons skip when the original research files are unavailable.

## Citation and License

[CITATION.cff](CITATION.cff) provides the software citation. The public release
needs the final paper citation, complete contributor attribution, and a
software license.
