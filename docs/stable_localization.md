# Stable Localization

The analysis asks whether the observed Grokking time lies between stable
Key–Key and Query–Key ETOC change times. The algorithm follows the available
observations and confirms intervals as the estimates stabilize. It does not
require 10,000 steps or any other total training length.

## What Counts as Stable

At each observation, fit both ETOC histories using the original two-mean
squared-error estimator. Let `a[j]` and `b[j]` denote the KK and QK change
times estimated at observation `j`. The default rule confirms an interval
when twenty consecutive observations satisfy:

```text
Both current signals and change-time estimates are available.
a[j] < b[j] at every observation in the window.
max(a) - min(a) <= 2 * observation_interval.
max(b) - min(b) <= 2 * observation_interval.
```

The observation interval comes from the first two recorded steps and remains
fixed. At a cadence of 100 steps, the default tolerance is 200 steps and the
twenty-observation window spans 1,900 steps. A different cadence scales the
tolerance. No accuracy values or Grokking reference enter this decision.

`StabilityConfig(window=20, tolerance_intervals=2)` controls the rule.
Window 20 is the default from version `0.1.0.dev3`; window 30 remains an
explicit option. Earlier versions use 10. The change affects persistence,
not the two-mean fit or its minimum segment size.
`tolerance_steps` optionally specifies an absolute tolerance instead. A zero
tolerance requires unchanged estimates. Regular observations are required
within each qualifying window; a missing measurement or changed cadence
restarts persistence.

Both fits retain the original minimum of ten finite measurements per segment.
The split is the first step of the right segment, with the earliest optimum
chosen among numerical ties. There are no added gain, amplitude, rise,
direction, boundary, or uniqueness filters.

## Confirmation and Later Changes

A confirmed episode stores its initial bounds and confirmation step. These
are different times: the estimated split describes a change in the earlier
signal; confirmation records when sufficient observations support stability.

The tracker continues to accumulate each estimate's range from the start of
the qualifying window. A range beyond tolerance, reversed or equal bounds,
missing signals, invalid fits, or a cadence gap ends the episode. Its final
accepted interval stays in the history. A fresh window is then necessary to
confirm another episode. Cumulative ranges prevent slow drift from passing
an indefinitely sliding test.

Every report exposes three views:

- `first`: the earliest confirmed episode and its original interval.
- `current`: the active episode and its latest interval, or `None`.
- `episodes`: every confirmation and closure, including unsuccessful brackets.

Membership tests the strict inequality `KK < Tg < QK`. Each episode's
`status` uses its original bounds and the reference available now.
`at_confirmation` instead checks whether that reference was available at
confirmation. A future reference gives `unresolved` at that time. The report's
top-level status describes `current`, including any accepted bound revisions.

These distinctions matter because a temporary plateau may end after more
observations arrive. The tracker preserves that evidence rather than
replacing the first interval with a later successful one.

## Use the Library

```python
from grokking_etoc import locate_stable_grokking

result = locate_stable_grokking(
    steps, kk_signal, qk_signal, grokking_time=observed_grokking_time,
)
print(result['current'])
print(result['status'])
```

Align `steps`, `kk_signal`, and `qk_signal` on one observation axis, using
`None` or `NaN` for missing ETOCs. Alternatively, supply test accuracy to
derive the reference from three consecutive observations at or above 90%:

```python
result = locate_stable_grokking(
    steps, kk_signal, qk_signal,
    test_accuracy=test_accuracy,
    accuracy_threshold=0.90,
    accuracy_count=3,
    accuracy_cadence=100,
)
```

Use accuracies in [0,1]. If accuracy follows a different schedule, provide
`accuracy_steps` and its `accuracy_cadence`. The third qualifying observation
confirms the reference, whose timestamp is the first of the three. Choose
the reference according to your task's definition of Grokking. The
[output guide](library_output.md) explains interval bounds and report statuses.

For live collection, call `monitor.localize_stable(...)` after an observation.
The monitor updates its tracker incrementally when `observe` or
`observe_signals` receives data. The batch function replays a recorded history;
optional `until` restricts the replay to a prefix. Both interfaces accept
`test_accuracy` and its sampling schedule instead of a supplied reference.
The package's benchmark command requires no horizon:

```bash
python -m grokking_etoc.check_stability
```

## Recorded-Run Evaluation

The initial replay specifies window 10 and sensitivity windows 5 and 20;
a subsequent comparison adds window 30. After these comparisons and the
[modulo97/127 experiments](moduli_transfer.md), version `0.1.0.dev3` adopts
window 20 as its default. The historical results below retain their settings.
The evaluation uses the original sixteen arithmetic runs and eight copy-first
controls. Their records end at 20,000 steps; that endpoint limits the available
evidence but is not a stopping condition in the algorithm. Source hashes are
verified, and no training is rerun. The arithmetic benchmark is bundled in
the package with its source provenance.

The Grokking reference uses the first of three consecutive test-accuracy
measurements at or above 90%, recorded 100 steps apart. The reference becomes
available only when all three observations exist. Copy controls reach train
and test thresholds together at step 100, so that accuracy reference does not
describe delayed generalization in those runs.

| Consecutive Observations | First Interval Contains Tg | At Least One Confirmed Interval Contains Tg | Active at Last Observation and Contains Tg | No Active Interval at Last Observation |
|---|---:|---:|---:|---:|
| 5 | 4/16 | 16/16 | 10/16 | 6/16 |
| 10 | 7/16 | 16/16 | 10/16 | 6/16 |
| **20 (default)** | **13/16** | **15/16** | **9/16** | **7/16** |
| 30 | 14/16 | 15/16 | 9/16 | 7/16 |

Window 10 confirms 40 episodes across the arithmetic runs; 29 initial
intervals contain Tg and 11 do not. Fourteen of the sixteen first episodes
later close. Two first confirmations precede availability of the reference;
their `at_confirmation` status is unresolved. With twenty observations,
fifteen runs ever confirm an episode and one does not.

All eight copy controls have confirmed, ordered episodes under each setting,
but none contains their accuracy reference. Therefore stability and ordering
alone do not classify a run as exhibiting grokking. Interval membership is a
separate comparison with the task's observed behavior.

"At least one" checks all episodes already chosen without Tg. It is a
retrospective coverage measure, not the success rate of the first confirmation
or a rule for stopping training. The first-confirmation and final-active
results remain visible alongside it. Window 20 produces thirteen correct
first intervals, two incorrect ones and one run without confirmation.

### Default Window 20 Per-Seed Results

The first interval uses the bounds at its confirmation. Current membership
uses the active interval at the last available observation. A dash denotes
no first confirmation; it does not mean that Grokking is absent.

| Task | Seed | First Confirmed At | First KK | Tg | First QK | First Contains Tg | Current Contains Tg |
|---|---:|---:|---:|---:|---:|---|---|
| Addition | 0 | 7,100 | 2,700 | 2,700 | 3,400 | No | Yes |
| Addition | 1 | 9,400 | 4,700 | 5,500 | 6,700 | Yes | Yes |
| Addition | 2 | 7,300 | 3,400 | 3,900 | 4,600 | Yes | No active interval |
| Addition | 3 | 7,500 | 2,500 | 3,800 | 4,900 | Yes | No active interval |
| Addition | 4 | - | - | 1,900 | - | No confirmation | No active interval |
| Addition | 5 | 9,600 | 3,700 | 5,700 | 7,000 | Yes | No active interval |
| Addition | 6 | 11,100 | 4,500 | 6,500 | 8,300 | Yes | Yes |
| Addition | 7 | 5,600 | 2,500 | 4,800 | 3,000 | No | Yes |
| Multiplication | 0 | 9,100 | 3,400 | 3,700 | 4,400 | Yes | No active interval |
| Multiplication | 1 | 8,700 | 3,500 | 4,500 | 6,000 | Yes | Yes |
| Multiplication | 2 | 7,700 | 2,600 | 3,200 | 4,400 | Yes | No active interval |
| Multiplication | 3 | 6,000 | 2,800 | 3,000 | 3,400 | Yes | Yes |
| Multiplication | 4 | 6,000 | 2,800 | 3,200 | 3,400 | Yes | Yes |
| Multiplication | 5 | 11,300 | 1,700 | 2,100 | 2,700 | Yes | Yes |
| Multiplication | 6 | 8,300 | 3,600 | 4,700 | 5,600 | Yes | No active interval |
| Multiplication | 7 | 11,500 | 2,500 | 2,900 | 3,000 | Yes | Yes |

The original fixed-10k result, 15/16, answers a different question: whether
the two fits at that shared endpoint bracket Tg. It remains reproducible via
`check_paper` and the [original localization guide](localization.md). The new
analysis preserves the fits and changes when interval confirmation occurs.
