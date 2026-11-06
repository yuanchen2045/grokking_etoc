# Online Grokking Warning Benchmark

The selected adjacent-mean rule correctly warns on 3/8 modulo113 validation
events within 2,000 steps, while warning on all four validation copy controls.
Its validation precision is 25%; the modulo97/127 transfer result is 6/8
correct warnings and 75% precision.

This report covers the current 32-run benchmark: sixteen modulo113
addition/multiplication runs (seeds 0–7), eight copy controls (seeds 0–7),
and eight modulo97/127 addition/multiplication runs (seeds 0–1 per task).
It summarizes the retained records using settings selected in the earlier
recorded-trace study; it does not reproduce that study's full population.
The same previously inspected traces supply this benchmark, so the reported
validation is a within-dataset comparison of frozen settings.

## Forecast and Scoring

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

## Frozen Method and Selection

Development uses modulo113 addition/multiplication seeds 0–3 and copy
seeds 0–3: eight events and four controls. Modulo113 seeds 4–7 plus copy
seeds 4–7 form validation; all eight modulo97/127 runs form transfer.
The earlier selection maximized development F1, then preferred fewer copy
warnings, higher precision, higher coverage and fixed configuration order.
The current benchmark reuses those selected settings without rerunning selection.

The original grid compared four methods (trailing slope, adjacent means,
fast/slow EWMA gap and local slope peak), widths 5/10 and normalized
thresholds 0.02/0.05: sixteen configurations. Scores use the fixed KK bound
0.5, ten valid warmup observations and two qualifying scores. Missing samples
or cadence gaps restart the local history and persistence.

The selected adjacent-mean rule uses two adjacent ten-point means and a
normalized threshold of 0.02: a raw KK mean difference of at least 0.01.
The first warning remains fixed; its earliest issuance is step 2,000 at the
recorded cadence. The retained primary warnings occur at steps 2,000–2,200.

## Results at the Primary Horizon

| Evaluation Group | Correct / All Warnings | Precision | Event Coverage | Copy Warnings | Median Lead for Correct Warnings |
|---|---:|---:|---:|---:|---:|
| Development | 6/12 | 50.0% | 6/8 | 4/4 | 1300 steps |
| Modulo113 validation + copy | 3/12 | 25.0% | 3/8 | 4/4 | 900 steps |
| Modulo97/127 transfer | 6/8 | 75.0% | 6/8 | — | 950 steps |

Validation contains three timely warnings, four premature warnings, one late
warning and four copy warnings. Transfer contains six timely and two
premature warnings. The full failure records remain in the per-run CSV.

## Baselines

The clock baseline reuses its development-selected issuance at step 2,500,
chosen from 1,000/1,500/2,000/2,500/3,000/4,000/5,000 steps. The earliest
baseline warns at the tenth observation, step 900. `early_rise_ablation`
adds the earlier fixed rise gate to the selected rule; `rise_clock` adds it
to the clock baseline. Their identical results show no benefit from that
gate in this benchmark.

| Method | Validation Precision | Validation Coverage | Transfer Precision | Transfer Coverage |
|---|---:|---:|---:|---:|
| `primary` | 25.0% | 3/8 | 75.0% | 6/8 |
| `early_rise_ablation` | 25.0% | 3/8 | 75.0% | 6/8 |
| `earliest` | 25.0% | 3/8 | 25.0% | 2/8 |
| `clock` | 16.7% | 2/8 | 75.0% | 6/8 |
| `rise_clock` | 16.7% | 2/8 | 75.0% | 6/8 |

At 2,000 steps, validation F1 is 0.30 for the signal rule and 0.20 for the
clock. Both have transfer F1 of 0.75, and both warn on every copy control.
The original acceptance targets require 75% precision, 50% coverage, no
validation-copy warnings and validation F1 above both clock baselines.
The current benchmark fails the validation precision, coverage and copy
requirements; transfer meets the precision and coverage targets for its
eight arithmetic runs.

## Forecast-Horizon Sensitivity

These predeclared secondary horizons reuse the same first warnings.

| Horizon | Validation Precision | Validation Coverage | Transfer Precision | Transfer Coverage |
|---|---:|---:|---:|---:|
| 10 observations (1,000 steps) | 16.7% | 2/8 | 50.0% | 4/8 |
| 20 observations (2,000 steps) | 25.0% | 3/8 | 75.0% | 6/8 |
| 50 observations (5,000 steps) | 58.3% | 7/8 | 100.0% | 8/8 |

## Per-Run Evidence and Use

The [per-run CSV](online_prediction_results.csv) contains 480 records:
32 runs × five methods × three horizons. It preserves first issuances,
event references, expiries, leads and outcomes for the current benchmark.
The [burn-in benchmark](online_prediction_burnin.md) reuses these traces
with the subsequently selected initial-time cutoff.

The prior selection and raw traces are preserved in the research workspace
under `output/grokking-online-20261105/`: `results/selection.json` records
selection, `data/metadata.json` records provenance, and `data/scalars.npz`
contains the observations. Those files describe the broader original study;
the linked CSV defines the population summarized here. This documentation
update checks retained records and recalculates summaries without training
or replaying a detector.

For the original experimental interface:

```python
from grokking_etoc.experimental import OnlineKKWarning, WarningConfig

detector = OnlineKKWarning(WarningConfig(
    family="mean_shift", width=10, threshold=0.02, horizon=20,
))
last_warning = None
for step, kk in measurements:
    result = detector.update(step, kk)
    if result["warning"] is not None and last_warning is None:
        last_warning = result["warning"]
        print(last_warning["issued_at"], last_warning["expires_at"])
```

A warning retains its original issuance and expiry. Its forecast interval is
evaluated against a subsequently observed event. See the
[current prediction guide](online_prediction.md) for the public interface.
