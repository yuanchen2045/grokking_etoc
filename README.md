# Grokking ETOC

Grokking ETOC measures changes in one-layer Transformer attention. It provides
two workflows: locate Grokking using stable ETOC change times, or issue an
online warning from incoming Key–Key ETOC measurements.

Localization checks the ordering:

```text
Key–Key Change Time < Grokking Time < Query–Key Change Time
```

The library updates both change-time estimates as training proceeds. When
they remain stable and the Query–Key time exceeds the Key–Key time, it
confirms an interval. It then checks whether the observed Grokking time lies
inside. **No fixed number of training steps is required.**

Localization and prediction have separate roles:

| Function | Input and Output | Status |
|---|---|---|
| Stable Localization | Stable ETOC change times and an observed Grokking time → interval membership | Available |
| Online Prediction | Incoming KK values → warning time and future interval | Available as an initial slope-based method |

The two-mean fit uses observations on both sides of a split. Its estimated
change time and the time when enough evidence becomes available therefore
have different meanings. The stability check uses only ETOC history; the
Grokking reference enters the interval comparison afterward.

The workflow is:

```text
Your one-layer Transformer + fixed probe inputs
    → query/key measurements during training
    → Key–Key and Query–Key ETOC histories
    → stable change-time interval
    → compare with your observed Grokking time
```

For online warnings, the workflow is:

```text
Incoming Key–Key ETOC → ignore initial observations → detect rapid changes
    → issue one warning → retain the warning and its expiry time
```

Start with [Online Prediction](#online-prediction) for this workflow, or
[Analyze Your Own Signals](#analyze-your-own-signals) for localization.
To record measurements from a model, use [Collect ETOCs](#collect-etocs-from-your-transformer).

## Installation

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -e .
```

Include PyTorch and plotting for model capture and figures:

```bash
python -m pip install -e ".[torch,plots]"
```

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

For observations 100 steps apart, the tolerance is 200 steps. The twenty
observations span 1,900 steps. `--window` and `--tolerance-intervals` adjust
these settings. Neither setting depends on the total training length.

The command saves `artifacts/paper_stability_w20.csv` and `.json`. The CSV
summarizes each seed; the JSON retains every confirmed episode and its closure.

Since version `0.1.0.dev3`, **window 20** is the default. To require a longer
stable period, select 30:

```bash
python -m grokking_etoc.check_stability --window 30
```

`first` describes the earliest confirmed interval; `current` describes the
interval that remains active now. Check both when reviewing a run. The
[result guide](#read-the-localization-result) explains their fields and statuses.

## Analyze Your Own Signals

Provide the recorded steps, Key–Key ETOC, Query–Key ETOC, and your independently
measured Grokking time:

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

The arrays share one training-step axis. Use `None` or `NaN` for missing ETOC
measurements. The function follows all supplied observations. Optional
`until` limits the replay to an available prefix and excludes future values.
Replace 6,500 with your run's independently measured Grokking time.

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

This uses the first of three consecutive observations at or above 90% test
accuracy, sampled 100 steps apart. All three observations must exist by the
latest included step. Accuracy fractions lie in [0,1]. If accuracy uses a different
sampling schedule, also pass `accuracy_steps` and its cadence.

Use your task's own Grokking definition through `grokking_time` when appropriate.
The accuracy threshold supplies a reference; evidence of delayed generalization
comes from the task's training and test behavior. The ETOC fits never use
accuracy or the reference time to select their splits.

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
3. Update the ETOCs and stability tracker at each observation.
4. Call `localize_stable` to compare the current interval with your available
   Grokking reference. Save the history to inspect subsequent changes.

```python
from grokking_etoc import ETOCMonitor, capture_qk


def extract_qk(model, inputs):
    # Adapt this call to your model's query/key interface.
    predictions, q, k = model(inputs, return_qk=True)
    return q, k


def track_training(model, probe_inputs, train_step, total_steps, every=100):
    monitor = ETOCMonitor(lag=every)

    def observe(step):
        q, k = capture_qk(model, probe_inputs, extract_qk)
        monitor.observe(step, q, k)

    observe(0)
    model.train()
    for step in range(1, total_steps + 1):
        train_step()
        if step % every == 0:
            observe(step)

    monitor.save("artifacts/monitor.json")
    return monitor
```

Here, `train_step()` performs one optimizer update using your procedure. Place
the fixed inputs on the model's device. Inputs may be a tensor, tuple, or
dictionary; your extractor decides how to pass them to the model.
`capture_qk` evaluates without gradients and restores the module training modes.

For a complete run, use your training budget and observation interval, then
check the current interval:

```python
import json

monitor = track_training(
    model, probe_inputs, train_step,
    total_steps=training_budget, every=observation_interval,
)
result = monitor.localize_stable(grokking_time=6500)

with open("artifacts/localization.json", "w", encoding="utf-8") as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
```

Use the monitor returned by `track_training`, or call this method from your
existing training loop after each observation. Your training procedure sets
`total_steps`; the interval tracker imposes no training budget. The method
also accepts test accuracy and its observation steps. Set
`ETOCMonitor(stability_config=StabilityConfig(...))` to customize persistence.

### Key Comparisons and Dimensions

The general measurement compares fixed pairs of keys from different probes
at matching token positions. It samples at most 4,096 unordered pairs once,
includes both directions in each head, and takes the pooled 90th percentile.
This supports continuous and context-dependent keys. Use `kk_positions` for
a fixed position subset, or supply explicit endpoint pairs:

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

To reproduce the paper's token comparisons, use:

```python
monitor = ETOCMonitor(
    probe_tokens,
    kk_mode="token_representatives",
    kk_positions=(0, 1),
    lag=100,
)
```

This preset chooses one key per unique token at each selected position and
checks that repeated occurrences yield the same key. The bundled paper traces
use this preset. Generic occurrence sampling defines a different comparison
set and need not reproduce the same signal.

Any positive head count works. If **head_dim** is odd, the monitor appends one
zero coordinate for the diagnostic calculation and keeps
`theta=sqrt(original_head_dim)`. It leaves the model's attention unchanged.
For padded inputs, select positions valid in every probe or prepare a fixed
valid selection in the extractor. `query_positions` and `key_positions`
select the Query–Key projector mixtures; all positions enter by default.

## Read the Localization Result

The [output guide](docs/library_output.md) shows an actual result, explains
the returned statuses, and compares windows20 and30 on the original runs.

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

The comparison is strict. Equality with either endpoint counts as `outside`.
Reversed bounds prevent stability confirmation. An absent stable interval or
an unavailable reference gives `unresolved`. These statuses describe interval
membership, not a classifier of whether the task exhibits grokking.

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

Each change-time fit needs ten finite measurements on both sides of the split.
Boundary and tied optima retain the original estimator's behavior. Stability
uses only estimate persistence and ordering, with no gain or rise threshold.

After confirmation, the tracker continues to measure the estimate ranges
from the start of that episode's qualifying window. If either range exceeds
the tolerance, ordering breaks, or observations are missing, it closes the
episode and waits for a fresh qualifying window. This prevents gradual drift
from passing indefinitely. Sampling gaps also restart persistence.

The `first` record never switches to a later, more favorable interval.
`first.status` compares its original bounds with the reference available now;
`first.at_confirmation` records whether the reference was available then.
Thus a later reference does not appear to have been known earlier.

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

Those endpoints reproduce historical results; they are not requirements for
the stability workflow. The [original localization guide](docs/localization.md)
records their definitions and results.

The [modulo97 and modulo127 experiments](docs/moduli_transfer.md) add eight
runs with delayed generalization. With window 20, the first confirmed
interval contains the reference in seven runs; one run has no confirmation
within 20k steps. Window 30 confirms six correct first intervals and leaves
two runs unconfirmed. All four modulo127 runs succeed under windows 10, 20
and 30. The report includes each seed, confirmation time and later closures.


## More Examples

```bash
python examples/replay_trace.py --task addition --until 10000 --plot
python examples/train_continuous.py --steps 2 --output artifacts/continuous.json
```

The first command plots and localizes a saved seed-6 run. The second checks
live measurement on continuous sequence regression with three heads and five
dimensions per head. It performs two CPU updates. The arithmetic training
example is `examples/train_demo.py`.

For a new modulus with full learning curves, q/k histories, ETOCs and interval
reports, run:

```bash
python examples/train_modular.py --modulus 47 --tasks addition multiplication --seeds 0 1 --steps 20000
```

This example uses the same architecture and optimizer with the new input and
output sizes. It evaluates windows10/20/30 together. `--steps` sets a training
budget; interval confirmation still depends on stability. Results go to
`artifacts/modular`. Use `--device cpu` when CUDA is unavailable.

## Online Prediction

Use `OnlineGrokkingPredictor` for the initial online method. Its defaults skip
ten sampling intervals, then check the slope over the last five KK values.
Two consecutive qualifying slopes trigger one warning. The rule uses only
step and KK values available now; QK and accuracy never enter the prediction.

```python
from grokking_etoc import OnlineGrokkingPredictor

predictor = OnlineGrokkingPredictor()

def observe_kk(step, kk_value):
    state = predictor.update(step, kk_value)
    if state["new_warning"]:
        print(state["warning"])
    return state
```

Call `observe_kk` once per measurement. A warning gives `issued_at` and
`expires_at`; `new_warning` identifies its first issuance. At a cadence of
100 steps, the cutoff is 1,000 steps and the forecast covers the next 2,000
steps after issuance. Warmup starts after the cutoff.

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

This configuration produces no warnings on eight copy controls. It detects
4/8 original validation events and 6/8 modulo97/127 events within 2,000 steps.
The predeclared 5,000-step comparison gives 7/8 and 8/8, respectively. These
are recorded-stream results, with development and validation kept separate.
This overview focuses on modulo113, modulo97/127 and copy tasks. The
[complete trial archive](docs/online_prediction_burnin.md) retains the other
exploratory settings and clock comparisons. Stable localization keeps its
default window of 20.

The [earlier alert prototype](docs/decision_evaluation.md) remains available
for research reproduction through `enable_prediction=True`. It is disabled
by default. That earlier API is separate from `OnlineGrokkingPredictor`;
neither changes the localization methods.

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
