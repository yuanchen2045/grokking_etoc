# Grokking Localization

The paper fits the Key–Key and Query–Key ETOC histories at a specified training
horizon $T$ and tests the strict bracket $T^{KK}(T) < T_g < T^{QK}(T)$. At 10,000
steps it contains `T_g` in 15/16 arithmetic runs. The
[experiment manifest](paper_experiments.md) specifies the cohort and result.

## Fixed-Horizon Analysis

The method fits each signal with two constant means. The split minimizes squared
error with at least ten finite observations on each side; the earliest
numerical tie wins. Its timestamp is the first sample in the right segment.
The fit uses all finite signal observations through the horizon. Test accuracy
provides the Grokking reference for comparing the two fitted change times.

```python
from grokking_etoc import locate_grokking
from grokking_etoc.benchmarks import load_paper_runs

run = load_paper_runs()[0]
result = locate_grokking(
    run["step"], run["kk"], run["qk"],
    horizon=10000, test_accuracy=run["test_accuracy"],
    accuracy_threshold=0.90, accuracy_count=3, accuracy_cadence=100,
)
print(result["status"], result["interval"], result["grokking_time"])
```

For your own arrays, align `steps`, `kk`, and `qk` on one observation axis;
use `None` or `NaN` for missing signals. Supply either `grokking_time` directly
or `test_accuracy`. An independent accuracy schedule can use `accuracy_steps`
and its `accuracy_cadence`. The default reference is the first of three
consecutive accuracies at least 90%; all three must exist by the horizon.
Thus an onset at 6,500 requires observations through 6,700 for confirmation.

`horizon` defaults to the last recorded ETOC step. A horizon beyond the
available history is rejected. `observed_at` records the last included
observation; it can be later than either estimated change time.

| Status | Meaning |
|---|---|
| `inside` | The two fits and reference exist and satisfy the strict bracket. |
| `outside` | All three exist, but the bracket fails, including equal or reversed bounds. |
| `unresolved` | A fit or the confirmed reference is unavailable. |

Without a reference, valid fits can still supply an ordered `interval` while
membership remains unresolved. For an existing monitor, use
`monitor.localize(horizon=10000, test_accuracy=accuracies)` with accuracy
values aligned to its recorded steps.

## Stable-Interval API

To follow the fitted times as training proceeds, use `locate_stable_grokking`
or `monitor.localize_stable`. These methods track when an ordered interval
stabilizes across consecutive observations. The fixed-horizon result above
uses `locate_grokking`.

```python
from grokking_etoc import StabilityConfig, locate_stable_grokking

result = locate_stable_grokking(
    steps, kk, qk,
    config=StabilityConfig(window=20, tolerance_intervals=2),
    grokking_time=observed_grokking_time,
)
print(result["first"], result["current"], result["status"])
```

The default confirms an interval after twenty consecutive observations with
available signals and valid ordered fits, $T^{KK}<T^{QK}$. Across that window,
each fitted time's range must be at most two sampling intervals. At cadence
100 this is a 200-step tolerance across a 1,900-step window. The first two
timestamps establish the cadence. Missing values or gaps reset persistence.

After confirmation, a range beyond tolerance, reversed bounds, invalid fits,
or missing observations closes the episode. The range accumulates from the
start of its qualifying window, so slow drift can close an episode. Another
complete window is then required to confirm a new one.

| Report field | Meaning |
|---|---|
| `first` | Earliest confirmed episode, with its original interval retained. |
| `current` | Active episode with its latest accepted bounds, or `None`. |
| `episodes` | All confirmations and closures. |
| `at_confirmation` | Membership using only the reference available at confirmation. |
| `status` | Membership of the current active interval with the reference available now. |

An episode's ordinary membership uses its original bounds and the reference
available now; `current` can include later accepted bound revisions.
`tolerance_steps` can replace the cadence-scaled tolerance. Batch replay's
`until` argument limits the available prefix. The same accuracy arguments as
`locate_grokking` can replace a supplied `grokking_time`.

## Localization and Warning Times

A fitted split locates a change within the observed signal history.
`observed_at` records how much history supports that estimate; for a stable
interval, the confirmation time records when the stability condition holds.
The [online predictor](online_prediction.md) reports `T_w`, the training step
at which incoming KK measurements first trigger a warning. Comparing `T_w`
with `T_g` measures how far in advance the warning arrives.
