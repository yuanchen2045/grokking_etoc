# Online Grokking Prediction

`OnlineGrokkingPredictor` reads one KK measurement at a time and retains the
first warning. The paper's frozen rule uses only KK and observation times.
Its 20-run online cohort gives 13/16 successful arithmetic warnings and 0/4
copy warnings under the [Table 1 criterion](paper_experiments.md#result-definitions).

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
at 4,100, and `T_g=3600`: a successful 1,500-step lead. The warning is issued
at the second qualifying check, not backdated to the first check.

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
A later warning never replaces the first one.

For model capture, pass `prediction_config=PredictionConfig()` to
`ETOCMonitor` and read `state["prediction"]` after each observation. The
[model integration guide](model_integration.md) shows the complete loop.
`track_response=False` skips temporal QK when only KK is needed.
For scalar signals, use `SignalMonitor(prediction_config=PredictionConfig())`
and `observe_signals(step, kk=kk_value, qk=qk_value)`; monitor missing values
use `None`.

## Frozen Rule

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
| `horizon=20` | Proposed interval ends 2,000 steps after actual warning issuance. |

If `b` is the fitted slope against indices `0, ..., width-1`, the score is
`abs(b) * (width-1) / 0.5`. Division by the fixed KK bound 0.5 explains the
configuration threshold 0.05. Both increasing and decreasing windows qualify.
The detector uses neither QK nor accuracy, and fits no timing regressor.
There is no required earlier rise or stable change-time estimate.

Changing these settings defines a different rule from Table 1. Changing
`horizon` alone changes the scored future interval while preserving issuance.
All interval counts scale with the established observation cadence.

## Output and Evaluation

| Field | Meaning |
|---|---|
| `new_warning` | True at the observation where the first warning is issued. |
| `warning.issued_at` | Actual first warning time `T_w`. |
| `warning.expires_at` | Inclusive end of the proposed future interval. |
| `warning.event_time` | Timestamp of the slope score, not a predicted Grokking time. |
| `score` / `signed_score` | Current fitted change magnitude and signed version. |
| `burn_in_until` / `retained_start` | Initial cutoff and first retained observation. |

`status` progresses through `waiting`, `burn_in`, `warming_up`, and
`monitoring`, then `forecast_active` and `forecast_expired` after issuance.
`report()` returns a detached snapshot. Expiration does not score success:
accuracy is supplied only to the separate evaluation.

The result code dates `T_g` to the first of three consecutive test accuracies
at least 90%, recorded 100 steps apart. For example, qualifying observations
at 4,800, 4,900, and 5,000 give `T_g=4800`, confirmed at 5,000. A warning at
4,900 is already late. The paper's success condition is:

```text
0 < T_g - T_w <= 2000
```

A warning whose interval ends before `T_g` is premature; one issued at or
after `T_g` is late. An event without a warning remains in the event denominator.
A copy warning counts as a control false alarm. Lead summaries include only
successful warnings. Evaluation always retains the actual first warning.

The [manifest](paper_experiments.md#draft-alignment) records the draft's
single-crossing discrepancy and omitted warmup, alongside the
[experiment scope](paper_experiments.md#scope).
