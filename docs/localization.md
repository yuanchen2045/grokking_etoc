# Grokking Localization

The paper fits the Key–Key and Query–Key ETOC histories at a specified training
horizon `T` and tests the strict bracket `T_KK(T) < T_g < T_QK(T)`. At 10,000
steps it contains `T_g` in 15/16 arithmetic runs. The
[experiment manifest](paper_experiments.md) specifies the cohort and result.

## Fixed-Horizon Analysis

Each signal is fitted by two constant means. The split minimizes squared
error with at least ten finite observations on each side; the earliest
numerical tie wins. Its timestamp is the first sample in the right segment.
All finite signal history through the horizon participates. Accuracy does
not select the split, and no stability or amplitude gate filters it.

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
membership remains unresolved. A copy control's early accuracy crossing is
not itself evidence of Grokking. For an existing monitor, use
`monitor.localize(horizon=10000, test_accuracy=accuracies)` with accuracy
values aligned to its recorded steps.

## Stable-Interval API

`locate_stable_grokking` and `monitor.localize_stable` retain an optional
incremental analysis. The paper's 15/16 fixed-horizon count does not use it.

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
available signals and valid ordered fits, `KK < QK`. Across that window,
each fitted time's range must be at most two sampling intervals. At cadence
100 this is a 200-step tolerance across a 1,900-step window. The first two
timestamps establish the cadence. Missing values or gaps reset persistence.
No accuracy or reference time enters interval selection.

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

A fitted split is an estimated earlier signal change. Its observation or
stability-confirmation time records when the necessary evidence exists.
Neither timestamp is automatically an advance warning. The
[online predictor](online_prediction.md) separately records actual first
warning issuance from the incoming KK history.
