# Online Grokking Prediction

`OnlineGrokkingPredictor` issues a warning when Key–Key ETOC changes rapidly
after an initial waiting period. It takes one measurement at a time, so the
same code works with an ongoing training run or an ordered saved stream.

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

Create a new predictor for each training run. Its first warning is immutable,
so later fluctuations do not repeatedly replace an inconvenient forecast.
The predictor does not accept QK, test accuracy or fitted change times.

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
[capture workflow](../README.md#collect-etocs-from-your-transformer) describes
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

Both rising and falling slopes qualify. At the default threshold, the fitted
KK change across four intervals must reach 0.025. The default first usable
sample is at 1,000 steps for observations every 100 steps. Warmup and
persistence make 2,000 the earliest possible issuance. These intervals scale
with the sampling cadence; they do not assume a total training budget.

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

## Recorded Results

The current overview covers modulo113, modulo97/127 and copy tasks. Settings
come from modulo113 arithmetic seeds 0–3 and copy seeds 0–3. The following
arithmetic results use runs outside that development subset.

| Evaluation Group | Event Within 2,000 Steps | Event Within 5,000 Steps |
|---|---:|---:|
| Modulo113 validation, seeds 4–7 | 4/8 | 7/8 |
| Modulo97/127, seeds 0–1 | 6/8 | 8/8 |

All eight copy controls remain silent, including four development and four
validation runs. The 5,000-step column is the predeclared horizon comparison;
the default remains 2,000 at the recorded cadence. These results replay
existing measurements in order. The
[complete experiment report](online_prediction_burnin.md) preserves all
exploratory settings, per-run outcomes and elapsed-time baselines.

## Relation to Localization

Prediction detects rapid changes in the KK measurements available now.
Localization fits KK and QK change times and checks whether an observed
Grokking event falls between them. Their outputs answer different questions,
and enabling prediction does not alter the localization rule or its default
stability window of 20.

The older `enable_prediction=True` option runs a separate historical decision
prototype. For this method, use `OnlineGrokkingPredictor()` or pass
`prediction_config=PredictionConfig()` to a monitor. The library rejects
enabling both prediction methods on the same monitor.
