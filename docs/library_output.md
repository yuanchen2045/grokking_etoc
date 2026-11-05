# What the Library Returns

The default is 20 consecutive observations. Construct the monitor with this
default, or pass `StabilityConfig(window=30)` for a longer stable period:

```python
from grokking_etoc import ETOCMonitor, StabilityConfig

monitor = ETOCMonitor(
    lag=100,
    stability_config=StabilityConfig(),  # Window 20, tolerance of two observation intervals.
)
```

Your training loop supplies actual query/key arrays at that cadence. The
model handles its input embedding. After an observation, provide the test
accuracy available so far:

```python
result = monitor.localize_stable(
    test_accuracy=recorded_test_accuracy,
    accuracy_steps=recorded_accuracy_steps,
    accuracy_cadence=100,
)
```

Alternatively, supply `grokking_time`. This method needs no total training
length. Window20 means twenty consecutive observations, not twenty steps.

## Actual Example

For the bundled addition seed6 trace, window20 returns this excerpt:

```json
{
  "observed_at": 20000,
  "stability_status": "stable",
  "status": "inside",
  "grokking_time": 6500,
  "first": {
    "interval": [4500, 8300],
    "confirmed_at": 11100,
    "closed_at": 12300,
    "status": "inside"
  },
  "current": {
    "interval": [3600, 8300],
    "confirmed_at": 14200,
    "closed_at": null,
    "status": "inside"
  }
}
```

The first episode closes when its estimates drift; a later episode becomes
active. The report retains both. The endpoints describe estimated changes,
whereas `confirmed_at` records when enough observations support stability.

| Situation | `stability_status` | `status` |
|---|---|---|
| Collecting a qualifying window | `waiting` | `unresolved` |
| Stable interval, reference unavailable | `stable` | `unresolved` |
| Stable interval contains observed Tg | `stable` | `inside` |
| Stable interval misses observed Tg | `stable` | `outside` |
| An active episode just closes | `unstable` | `unresolved` |

After closure, the tracker returns to `waiting` while collecting another
window. Equality with an endpoint counts as `outside`.

Without accuracy or a supplied reference, `monitor.localize_stable()` still
returns intervals. The same seed6 example then has `stability_status="stable"`
but `status="unresolved"`. Accuracy that never reaches the declared criterion
also leaves membership unresolved; this differs from an observed Tg outside
the interval.

The result is a Python dictionary. `monitor.save(path)` saves signal history
and tracking state. Use `json.dump(result, ...)` for the reference-annotated
result. `python -m grokking_etoc.check_stability --window 20` supplies a terminal
table and CSV/JSON outputs for the sixteen-run benchmark.

## Window20 Versus Window30

The additional requested replay of sixteen modulo113 runs gives:

| Window | First Inside / Outside / Unconfirmed | At Least One Episode Contains Tg | Median First Confirmation | Median Confirmation Minus Tg |
|---|---|---|---:|---:|
| 10 | 7 / 9 / 0 | 16/16 | 5,650 (n=16) | 1,850 (n=16) |
| 20 | 13 / 2 / 1 | 15/16 | 8,300 (n=15) | 3,900 (n=15) |
| 30 | 14 / 1 / 1 | 15/16 | 9,700 (n=15) | 5,200 (n=15) |

Window30 improves the first bracket count here and confirms later. Addition
seed0 remains outside and seed4 never confirms. "At least one" is retrospective
coverage over recorded episodes, not first-confirmation success. The default
is20 from version `0.1.0.dev3`; the earlier transfer evaluations explicitly
compare windows10/20/30 and retain their original settings. On the eight new
modulo97/127 runs, window20 confirms seven correct first intervals and leaves
one run unconfirmed; window30 confirms six and leaves two unconfirmed. See
the [transfer report](moduli_transfer.md) for each seed and later closures.
