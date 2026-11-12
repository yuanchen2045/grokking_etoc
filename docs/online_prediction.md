# Online Grokking Prediction

`OnlineGrokkingPredictor` issues a warning when Key–Key ETOC changes rapidly
after an initial waiting period. It takes one measurement at a time, so the
same code works with an ongoing training run or an ordered saved stream.
The default method is `kk_slope_burnin_v1`.

The workflow is:

```text
Train your model → measure KK on fixed probes → update the predictor
    → receive a warning and a future interval → continue recording
```

## Start With a Saved Stream

From the repository root, run:

```bash
python examples/predict_online.py --task addition
```

This replays the bundled seed-6 addition measurements. It writes the final
prediction and step-by-step history to `artifacts/online_prediction.json`.
It does not train a model. The prediction reads only steps and KK values.

The default rule issues this warning:

```json
{
  "issued_at": 2600,
  "expires_at": 4600,
  "horizon_intervals": 20,
  "cadence_steps": 100,
  "direction": "decrease"
}
```

These are selected fields from the result. The complete warning also records
its score and method. This example demonstrates an actual warning, including
its timing: the observed Grokking event is at 6,500, outside this default
2,000-step interval. The first warning remains visible after its interval expires.

To stop the replay while the interval is active, or select a different horizon:

```bash
python examples/predict_online.py --task addition --until 3000
python examples/predict_online.py --task addition --horizon-intervals 50
python examples/predict_online.py --task copy --output artifacts/copy_prediction.json
```

The copy example completes without a warning. `--until` only limits the
available prefix; the detector does not require a fixed final training step.

## Supply Your Own KK Measurements

```python
from grokking_etoc import OnlineGrokkingPredictor

predictor = OnlineGrokkingPredictor()

def record_measurement(step, kk_value):
    result = predictor.update(step, kk_value)
    if result["new_warning"]:
        warning = result["warning"]
        print("Warning issued at:", warning["issued_at"])
        print("Forecast interval ends at:", warning["expires_at"])
    return result
```

Call this function once at every observation. Use increasing integer training
steps and KK values in [0, 0.5]. For this standalone interface, `None` or
`NaN` means a missing measurement. The first two timestamps establish the
sampling interval. Keep that interval fixed; missing observations and gaps
restart the local warmup and persistence check.

Create a new predictor for each training run. It accepts only steps and KK
measurements and retains at most one forecast: the first warning issued
during that run.

## Connect It to a Transformer

The model keeps its own input embedding. Provide the query and key arrays
that enter attention, with shape `[probe, head, token, head_dim]`, using the
same fixed probes at every observation.

```python
from grokking_etoc import ETOCMonitor, PredictionConfig, capture_qk

def train_with_warnings(model, probe_inputs, extract_qk, train_step,
                        total_steps, every=100):
    monitor = ETOCMonitor(
        lag=every,
        prediction_config=PredictionConfig(),
    )

    def observe(step):
        q, k = capture_qk(model, probe_inputs, extract_qk)
        result = monitor.observe(step, q, k)
        prediction = result["prediction"]
        if prediction["new_warning"]:
            print(prediction["warning"])

    observe(0)
    model.train()
    for step in range(1, total_steps + 1):
        train_step()
        if step % every == 0:
            observe(step)

    monitor.save("artifacts/training_monitor.json")
    return monitor
```

`extract_qk(model, inputs)` returns the current query/key tensors;
`train_step()` performs your optimizer update. The existing
[capture workflow](model_integration.md) describes
this model interface. `capture_qk` restores the model's training modes after
measurement. Predictions appear under `result["prediction"]`; the monitor
also retains its localization fits and stable intervals.

Set `track_response=False` if you only need KK measurements and warnings.
This skips the temporal QK calculation. To replay existing scalar signals
through the same combined workflow, use
`SignalMonitor(prediction_config=PredictionConfig())` and
`observe_signals(step, kk=kk_value, qk=qk_value)`. Use `None` for missing
measurements in the monitor interface.

## Configure the Rule

```python
from grokking_etoc import OnlineGrokkingPredictor, PredictionConfig

predictor = OnlineGrokkingPredictor(PredictionConfig(
    burn_in_intervals=10,
    width=5,
    threshold=0.05,
    warmup=10,
    persistence=2,
    horizon=20,
))
```

| Setting | Meaning |
|---|---|
| `burn_in_intervals` | Discard measurements before this many intervals from the first timestamp. |
| `width` | Number of recent KK values used for a straight-line fit. |
| `threshold` | Minimum absolute fitted change across the window, divided by the KK bound 0.5. |
| `warmup` | Consecutive valid measurements required after the cutoff or a gap. |
| `persistence` | Consecutive eligible scores required at or above the threshold. |
| `horizon` | Number of future sampling intervals covered by the warning. |

For the latest `width` values, fit a line against observation indices
`0, ..., width - 1`. If its slope is `b`, the detector computes
`score = abs(b) * (width - 1) / 0.5`. This uses the fixed KK bound rather than
a maximum estimated from future data. With `width=5`, a score of 0.05
corresponds to an absolute fitted KK change of 0.025 across four intervals.

Both rising and falling slopes qualify. The rule does not require an earlier
rise or wait for a change-time estimate to stabilize. It detects a sufficiently
large recent change, rather than identifying the largest slope in a full run.

For observations starting at step 0 and spaced 100 steps apart, the first
retained sample is at step 1,000. The tenth retained observation is at 1,900;
two consecutive eligible scores make 2,000 the earliest possible issuance.
Missing observations or cadence gaps restart warmup and persistence. All
interval counts use the sampling cadence established by the first two timestamps.

`horizon=50` requests a wider forecast interval. It does not change when the
warning triggers. Changing any detector setting defines a different rule
from the default tested configuration.

## Read the Output

| Field | Meaning |
|---|---|
| `status` | Current stage listed below. |
| `new_warning` | True on the observation where the first warning appears. |
| `warning` | The first warning, or `None` before issuance. |
| `warning.issued_at` | Actual training step when evidence triggers the warning. |
| `warning.expires_at` | Inclusive end of the proposed future interval. |
| `warning.event_time` | Signal timestamp; this is not an estimate of Grokking time. |
| `score` / `signed_score` | Current slope magnitude and its signed version. |
| `burn_in_until` / `retained_start` | Initial cutoff and first retained observation. |

The stages are `waiting`, `burn_in`, `warming_up`, `monitoring`,
`forecast_active` and `forecast_expired`. The forecast covers
`issued_at < T_g <= expires_at`. Expiration means that the interval has
ended. Since the predictor receives no accuracy, it does not label the
forecast successful or unsuccessful. That comparison belongs to evaluation.

`report()` returns a detached snapshot of the latest state. A monitor's
`save(path)` includes the prediction and the scalar measurement history.
Use `new_warning` inside the observation loop to avoid repeated notifications.

## Evaluate the First Warning

Choose an event definition and a forecast horizon before scoring the runs.
Our benchmark records test accuracy every 100 steps. It defines `T_g` as the
first of three consecutive observations at or above 90%; the third confirms
that reference. For example, qualifying observations at 4,800, 4,900 and
5,000 give `T_g=4800`, confirmed at 5,000. A warning at 4,900 is already late.

Let `T_a` be the actual first warning time and `delta` the sampling interval.
The default success condition is:

```text
T_a < T_g <= T_a + 20 * delta
```

At the recorded cadence, the forecast covers the next 2,000 steps. Evaluation
uses the first warning even if a later signal change would give a better
interval. It never moves issuance back to an earlier fitted change time.

| Outcome | Rule |
|---|---|
| Hit | The first warning precedes `T_g`, and its interval contains `T_g`. |
| Premature | The first warning's interval ends before `T_g`. |
| Late | The first warning occurs at or after `T_g`. |
| Missed event | An observed event receives no warning. |
| Control false alarm | A predefined non-Grokking control receives a warning. |

Event coverage divides hits by all observed Grokking events, including events
with no warning. Warning precision divides hits by all warnings with resolved
outcomes. Report copy false alarms separately as warned controls divided by
all copy controls. If training stops before an outcome is known, keep that
case unresolved until sufficient follow-up is available.

The accuracy criterion supplies a reference time for the arithmetic tasks.
Their training accuracy reaches the threshold earlier, establishing the
generalization delay. Copy runs are predefined controls even though they
quickly reach high accuracy; reaching 90% alone does not establish Grokking.

## Recorded Results

The November 11, 2026 evaluation keeps the existing default after a comparison
of 48 alternatives based on pooled KK, individual heads, and time since the
initial KK warning. The original rule's settings come from modulo113
arithmetic and copy seeds 0–3; that selection history appears in the
[original benchmark report](online_prediction_burnin.md).

| Evaluation Group | Timely Events | Warning Precision | Copy Warnings |
|---|---:|---:|---:|
| Previously inspected runs: 28 events and 10 controls | 20/28 | 20/28 (71.4%) | 0/10 |
| Six additional runs: 4 events and 2 controls | 2/4 | 2/4 (50.0%) | 0/2 |

The 38 known runs include modulo113 arithmetic seeds 0–9 and copy seeds 0–9,
plus modulo97/127 arithmetic seeds 0–1. These runs inform development and
method comparison. Their score is not an independent test result.

The six additional runs use new seeds and modulus 109. Candidate settings
are frozen before their outcomes are inspected. The default rule gives:

| Task | Modulus | Seed | `T_g` | First Warning | Expiry | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Addition | 113 | 10 | 3800 | 2600 | 4600 | Hit |
| Multiplication | 113 | 10 | 2700 | 2500 | 4500 | Hit |
| Copy | 113 | 10 | — | — | — | No warning |
| Copy | 113 | 11 | — | — | — | No warning |
| Addition | 109 | 10 | 8000 | 2900 | 4900 | Premature |
| Multiplication | 109 | 10 | 4900 | 2500 | 4500 | Premature |

All 44 run outcomes appear in the
[current results CSV](online_prediction_current_results.csv). The `cohort`
column separates known runs from the six additional runs; `source_split`
preserves each run's earlier grouping.

The best selected alternative hits 21/28 known events. When each seed group
is held out and only the other groups select the method, the selection
procedure hits 14/28 versus the default's 20/28. The selected alternative
also hits 2/4 additional events with 0/2 copy warnings. These comparisons
support retaining the simpler default.

## Relation to Localization

Prediction detects rapid changes in the KK measurements available now.
Localization fits KK and QK change times and checks whether an observed
Grokking event falls between them. Their outputs answer different questions,
and enabling prediction does not alter the localization rule or its default
stability window of 20.

The paper's 15/16 localization result measures interval membership. It does
not count forecasts issued before Grokking. Prediction's `horizon=20`
specifies a future interval; localization's `window=20` specifies how long
the fitted change times must remain stable.

The older `enable_prediction=True` option runs a separate historical decision
prototype. For this method, use `OnlineGrokkingPredictor()` or pass
`prediction_config=PredictionConfig()` to a monitor. The library rejects
enabling both prediction methods on the same monitor.

## Limitations

The current framework and experiments cover one-layer Transformers. The
reported prediction results use recorded modular-arithmetic and copy runs
replayed in chronological order. The six additional runs test new seeds and
a new modulus, rather than new task types or live training interventions.

The slope score measures change magnitude, not the probability of Grokking.
The default horizon is twenty sampling intervals, so changing the cadence
changes its duration in training steps. The reported success rates use a
100-step cadence and a 2,000-step horizon. They do not establish accuracy
for arbitrary tasks or sampling schedules.
