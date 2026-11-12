# Online Warnings With an Initial Time Threshold

The selected burn-in rule correctly warns on 4/8 modulo113 validation
events within 2,000 steps and stays silent on all four validation copy
controls. The modulo97/127 transfer result is 6/8 correct warnings.
Validation precision is 50%; transfer precision is 75%.

This report covers the original 32-run benchmark: sixteen modulo113
addition/multiplication runs (seeds 0–7), eight copy controls (seeds 0–7),
and eight modulo97/127 addition/multiplication runs (seeds 0–1 per task).
It summarizes the retained records using settings selected in the earlier
recorded-trace study; it does not reproduce that study's full population.
The same previously inspected traces supply this benchmark, so the reported
validation is a within-dataset comparison of frozen settings.
The [current evaluation](online_prediction.md#recorded-results) extends the
record to 44 runs and retains the same default configuration.

## Rule and Timing

The rule discards observations before ten sampling intervals from the first
supplied step, then starts a fresh history. After ten valid warmup observations,
it fits the last five KK values, multiplies the absolute slope by four intervals
and divides by 0.5. Two consecutive scores of at least 0.05 issue one warning.
Both rising and falling KK changes qualify.

At cadence 100, the cutoff is step 1,000 and the earliest warning is step
2,000 after warmup and persistence. Missing samples or cadence gaps restart
local scoring. The first warning remains fixed at its actual issuance.
The cutoff and forecast horizon scale with the observation interval; the
reported performance applies to the recorded 100-step cadence.

## Frozen Selection

Development uses modulo113 addition/multiplication seeds 0–3 and copy
seeds 0–3: eight events and four controls. Modulo113 seeds 4–7 plus copy
seeds 4–7 form validation; all eight modulo97/127 runs form transfer.
The earlier selection maximized development F1, then preferred fewer copy
warnings, higher precision, higher coverage and fixed configuration order.
The current benchmark reuses those selected settings without rerunning selection.

This adaptive second trial followed the first trial's copy warnings. Its
grid combined cutoffs 0/5/10/15/20 with the original sixteen configurations,
for 80 development candidates. The table records each cutoff's selected
method, so parameters other than the cutoff also vary between rows.

| Ignored Intervals | Selected Method | Width | Threshold | Timely Events / 8 | Copy Warnings / 4 |
|---:|---|---:|---:|---:|---:|
| 0 | mean_shift | 10 | 0.02 | 6/8 | 4/4 |
| 5 | mean_shift | 10 | 0.02 | 7/8 | 4/4 |
| 10 | slope | 5 | 0.05 | 7/8 | 0/4 |
| 15 | slope | 5 | 0.05 | 7/8 | 0/4 |
| 20 | slope | 5 | 0.05 | 5/8 | 0/4 |

Cutoffs 10 and 15 tie under the selection criteria, and the fixed ordering
selects 10. The selected rule uses slope width 5 and threshold 0.05.

## Forecast and Results

Grokking time T_g is the first of three consecutive test-accuracy observations
at least 90%, recorded every 100 steps; the third observation confirms it.
All 24 arithmetic runs in this benchmark have an observed T_g. The eight
copy controls have no delayed-generalization event.

A correct warning satisfies `issued_at < T_g <= issued_at + horizon * 100`.
The primary horizon is 20 observations (2,000 steps). A warning whose expiry
precedes T_g is premature; one at or after T_g is late; a warning on a copy
control is false. Precision divides correct warnings by all warnings, and
coverage divides correct warnings by observed arithmetic events. All warning
outcomes in this benchmark are resolved. Accuracy enters evaluation after
replay; the detector receives only the current step and KK.

| Evaluation Group | Correct / All Warnings | Precision | Event Coverage | Copy Warnings | Median Lead for Correct Warnings |
|---|---:|---:|---:|---:|---:|
| Development | 7/8 | 87.5% | 7/8 | 0/4 | 1300 steps |
| Modulo113 validation + copy | 4/8 | 50.0% | 4/8 | 0/4 | 750 steps |
| Modulo97/127 transfer | 6/8 | 75.0% | 6/8 | — | 700 steps |

At 2,000 steps, validation contains four timely warnings, three premature
warnings, one late warning and four silent copy controls. Transfer contains
six timely and two premature warnings. The original 75% precision target
fails in validation; transfer meets that target and the 50% coverage target
on its eight arithmetic runs.

## Baselines

The first trial's selected rule appears as `initial_primary`. The clock and
rise-gated clock reuse the original development-selected step 2,500.

| Method | Validation Precision | Validation Coverage | Transfer Precision | Transfer Coverage |
|---|---:|---:|---:|---:|
| `burnin_primary` | 50.0% | 4/8 | 75.0% | 6/8 |
| `initial_primary` | 25.0% | 3/8 | 75.0% | 6/8 |
| `clock` | 16.7% | 2/8 | 75.0% | 6/8 |
| `rise_clock` | 16.7% | 2/8 | 75.0% | 6/8 |

The burn-in configuration reduces validation copy warnings from four to zero
and increases timely validation events from three to four. Because the
selected family also changes from adjacent means to slope, this comparison
describes the configuration as a whole. The burn-in rule and clock each
correctly warn on 6/8 transfer events at 2,000 steps; the clock also warns
on all eight copy controls across development and validation.

The original acceptance targets also require validation coverage of at least
50%, no validation-copy warnings and validation F1 above both clock baselines.
The burn-in rule meets these three requirements, but its 50% validation
precision leaves overall acceptance unmet.

## Forecast-Horizon Sensitivity

These predeclared secondary horizons reuse the same first warnings.

| Horizon | Validation Precision | Validation Coverage | Transfer Precision | Transfer Coverage |
|---|---:|---:|---:|---:|
| 10 observations (1,000 steps) | 37.5% | 3/8 | 62.5% | 5/8 |
| 20 observations (2,000 steps) | 50.0% | 4/8 | 75.0% | 6/8 |
| 50 observations (5,000 steps) | 87.5% | 7/8 | 100.0% | 8/8 |

At 5,000 steps the clock covers 6/8 validation events and 8/8 transfer events,
compared with 7/8 and 8/8 for the burn-in rule. This horizon changes how
warnings are scored; it was not used to replace the primary 2,000-step horizon.

## Per-Run Evidence and Use

The [per-run CSV](online_prediction_burnin_results.csv) contains 384 records:
32 runs × four methods × three horizons. It retains all warnings, silent runs
and failed forecasts within the current benchmark. The
[first benchmark](online_prediction_trial.md) reports the earlier selected rule.

The research workspace retains `output/grokking-online-20261105/` unchanged.
`burnin_results/selection.json` records the prior grid and selection;
`data/metadata.json` and `data/scalars.npz` preserve run provenance and raw
observations. These archival files describe the broader original study,
while the linked CSV defines this report's current population. This update
checks retained records and recalculates summaries without training or
replaying a detector.

For the original experimental interface:

```python
from grokking_etoc.experimental import BurnInKKWarning, WarningConfig

warning_detector = BurnInKKWarning(
    WarningConfig(
        family="slope", width=5, threshold=0.05,
        warmup=10, persistence=2, horizon=20,
    ),
    burn_in_intervals=10,
)

for step, kk_value in measurements:
    state = warning_detector.update(step, kk_value)
    warning = state["warning"]
    if warning is not None and warning["issued_at"] == step:
        print(warning["issued_at"], warning["expires_at"])
```

The [current prediction guide](online_prediction.md) documents the public
interface. A warning's signal `event_time` identifies detector activity;
forecast scoring uses its actual `issued_at` and a later observed T_g.
