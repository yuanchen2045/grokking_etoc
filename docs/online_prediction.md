# Online Grokking Prediction

`OnlineGrokkingPredictor` detects rapid changes in the KK signal as training
proceeds. It reads one measurement at a time and issues a warning when the
fitted change passes the threshold at two consecutive checks. On the paper's online cohort, the rule
gives 13/16 successful arithmetic warnings and 0/4 copy warnings under the
[Table 1 criterion](paper_experiments.md#result-definitions).

## Replay the Paper Cohort

```bash
python -m grokking_etoc.check_prediction --output artifacts/prediction
python examples/predict_online.py --task addition --seed 12
python examples/predict_online.py --task copy --seed 12 --output artifacts/copy_prediction.json
```

The first command reproduces Table 1 and saves per-run and summary CSV/JSON.
The example replays a single recorded stream and saves its history to
`artifacts/online_prediction.json` by default. Seed 12 is the default;
arithmetic seeds 12–19 and copy seeds 12–15 belong to this cohort.
`--until` limits replay to the available prefix.

For addition seed 12, the first warning is at step 2,100, its interval ends
at 4,100, and `T_g=3600`: Grokking follows the warning by 1,500 training steps.
The second qualifying check determines the warning time.

## Supply KK Measurements

```python
from grokking_etoc import OnlineGrokkingPredictor

predictor = OnlineGrokkingPredictor()
for step, kk_value in measurements:
    result = predictor.update(step, kk_value)
    if result["new_warning"]:
        print(result["warning"])
```

Use one predictor per run, increasing integer steps, and KK values in [0, 0.5].
`None` or `NaN` denotes a missing measurement. The first two timestamps set
the cadence. Missing values and gaps restart warmup and consecutive checks.
The predictor retains the first warning for evaluation.

For model capture, pass `prediction_config=PredictionConfig()` to
`ETOCMonitor` and read `state["prediction"]` after each observation. The
[model integration guide](model_integration.md) shows the complete loop.
`track_response=False` skips temporal QK when only KK is needed.
For scalar signals, use `SignalMonitor(prediction_config=PredictionConfig())`
and `observe_signals(step, kk=kk_value, qk=qk_value)`; monitor missing values
use `None`.

## Warning Rule

```python
from grokking_etoc import OnlineGrokkingPredictor, PredictionConfig

predictor = OnlineGrokkingPredictor(PredictionConfig(
    burn_in_intervals=10, width=5, threshold=0.05,
    warmup=10, persistence=2, horizon=20,
))
```

| Setting | Interpretation at the paper's 100-step cadence |
|---|---|
| `burn_in_intervals=10` | Discard measurements before step 1,000, relative to a step-0 start. |
| `warmup=10` | Require ten consecutive retained observations; first eligible check is step 1,900. |
| `width=5` | Fit a least-squares line over the last five KK values, spanning 400 steps. |
| `threshold=0.05` | Require absolute fitted endpoint change at least 0.025 on the raw KK scale. |
| `persistence=2` | Require two consecutive qualifying checks; earliest possible issuance is 2,000. |
| `horizon=20` | Forecast window ends 2,000 steps after warning issuance. |

If `b` is the fitted slope against indices `0, ..., width-1`, the score is
`abs(b) * (width-1) / 0.5`. Division by the fixed KK bound 0.5 explains the
configuration threshold 0.05. Both increasing and decreasing windows qualify.

The configuration above reproduces Table 1. To change the forecast window,
adjust `horizon`; the warning time stays the same. Interval counts scale with
the observation cadence, so a horizon of 20 spans 2,000 training steps when
measurements arrive every 100 steps.

## Output and Evaluation

| Field | Meaning |
|---|---|
| `new_warning` | True at the observation where the first warning is issued. |
| `warning.issued_at` | Actual first warning time `T_w`. |
| `warning.expires_at` | Inclusive end of the forecast window. |
| `warning.event_time` | Observation time associated with the triggering slope score. |
| `score` / `signed_score` | Current fitted change magnitude and signed version. |
| `burn_in_until` / `retained_start` | Initial cutoff and first retained observation. |

`status` progresses through `waiting`, `burn_in`, `warming_up`, and
`monitoring`, then `forecast_active` and `forecast_expired` after issuance.
`report()` returns a detached snapshot of this state. To evaluate a warning,
compare its time with the Grokking reference from test accuracy.

The replay dates `T_g` to the first of three consecutive test accuracies
at least 90%, recorded 100 steps apart. For example, qualifying observations
at 4,800, 4,900, and 5,000 give `T_g=4800`, confirmed at 5,000. A warning at
4,900 falls after this onset and counts as late. A successful warning satisfies:

```text
0 < T_g - T_w <= 2000
```

A warning whose window ends before `T_g` is too early; one issued at or
after `T_g` is late. The success rate counts all 16 arithmetic runs, including
runs without a warning. The false-warning rate counts copy runs with a warning
among the four controls. For successful warnings, `T_g - T_w` gives the number
of training steps between the first warning and Grokking; the results table
reports its median, shortest, and longest values.
