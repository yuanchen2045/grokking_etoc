# Online Warnings With an Initial Time Threshold

Discarding initial KK observations removes all eight copy-task warnings in
this trial. The selected rule ignores the first ten observation intervals,
then detects a large trailing slope. With observations every 100 steps, the
cutoff is 1,000 steps. The rule warns before Grokking within the next 2,000
steps in 4/8 original validation runs and 6/8 modulo97/127 runs.

This is a second trial prompted by the initial false warnings. It reuses the
same recorded runs. Its settings use the development subset only, but the
remaining curves were inspected previously; this is not a new blind trial.
All detector updates receive only the current step and KK value.

## Rule and Timing

1. Ignore observations before ten sampling intervals from the first supplied step.
2. Start a fresh history at that cutoff. Require ten consecutive valid observations.
3. Fit a straight line to the last five KK values. Multiply the absolute slope
   by four intervals and divide by the known KK bound, 0.5.
4. Issue one warning after this score reaches 0.05 at two consecutive eligible observations.

The score threshold corresponds to a fitted KK change of 0.025 over four
sampling intervals. Both increases and decreases qualify. Among the 28 issued
warnings, 10 follow an increase and 18 follow a decrease. This is a detector
of rapid change, not an assertion that KK must rise at the warning time.

The earliest possible warning is step 2,000 at the recorded cadence: the
1,000-step cutoff comes before warmup and persistence. A warning uses its
actual issuance time. It never gets moved backward to the start of a change.
The method does not claim to identify the largest slope in the complete run,
because a larger future slope is unknown at issuance.

Missing values or sampling gaps reset the local score history and persistence.
The first warning remains immutable. The initial cutoff is an elapsed-time
threshold, not a requirement on the total training budget.

## Selection

The development set contains modulo113 addition and multiplication seeds
0–3, plus copy seeds 0–3: eight Grokking events and four controls. The grid
compares cutoffs of 0, 5, 10, 15 and 20 observation intervals with the original
16 slope, mean-shift, moving-average and local-peak configurations.
Select development F1, then fewer control warnings, higher precision, higher
coverage and fixed configuration order. Save the selected configuration
before replaying the other runs. No test accuracy, QK values or fitted
two-mean change times enter a detector update.

The table gives each cutoff's best development configuration. Method selection
also changes across rows; this is not a comparison holding every parameter fixed.
The primary forecast horizon remains 20 intervals throughout selection.

| Ignored Intervals | Selected Method | Width | Threshold | Timely Events / 8 | Copy Warnings / 4 |
|---:|---|---:|---:|---:|---:|
| 0 | mean_shift | 10 | 0.02 | 6/8 | 4/4 |
| 5 | mean_shift | 10 | 0.02 | 7/8 | 4/4 |
| 10 | slope | 5 | 0.05 | 7/8 | 0/4 |
| 15 | slope | 5 | 0.05 | 7/8 | 0/4 |
| 20 | slope | 5 | 0.05 | 5/8 | 0/4 |

The cutoffs of 10 and 15 intervals tie on the development selection
criteria, so the fixed ordering selects 10. A cutoff of 20 loses two timely
development events. Longer burn-in therefore does not improve every result.

## Evaluation

Grokking time is the first of three consecutive test accuracies of at least
90%, sampled every 100 steps. Accuracy enters scoring only after the warning
replay. A forecast succeeds when issuance is strictly before this time and
the event occurs within the stated horizon. A warning before the event but
outside that horizon is too early. A warning at or after the event is late.

The primary horizon is 2,000 steps. The 5,000-step horizon below is the
predeclared sensitivity comparison, not a new parameter selection.

| Evaluation Group | Timely Events: 2,000 Steps | Timely Events: 5,000 Steps | Copy Warnings |
|---|---:|---:|---:|
| Development | 7/8 | 8/8 | 0/4 |
| Original Validation | 4/8 | 7/8 | 0/4 |
| Modulo97/127 | 6/8 | 8/8 | — |
| Modulo47 | 0/1 | 0/1 | — |

Original validation uses modulo113 seeds 4–7 and copy seeds 4–7.
The arithmetic outcomes at 2,000 steps are four timely, three too early and
one late. All eight arithmetic runs produce a warning; all four copy controls
remain silent. Warning precision and event coverage both equal 50%.
The timely warnings lead Grokking by 100–1,500 steps, with a median of 750.

Modulo97/127 contributes eight observed events. Six warnings are timely and
two are too early for 2,000 steps. Timely lead times span 200–1,200 steps,
with a median of 700. All eight events fit the 5,000-step forecast.

Modulo47 contributes one observed event and three runs without the test
reference through 40,000 steps. All four receive warnings. The observed event
occurs at step 27,200, after a warning at step 3,600. The other three forecasts
expire with sufficient follow-up and no event. Thus none of these four warnings
succeeds at either horizon. These observations do not establish that the three
remaining runs would never Grok with further training.

Across the twelve transfer runs, 6/12 warnings are correct and 6/9 observed
events receive timely warnings at 2,000 steps. There are no unresolved warning
outcomes. The predeclared 75% precision target therefore fails in both original
validation and aggregate transfer, although copy-control rejection improves.

## Baselines and Interpretation

The first trial selects a mean-shift detector without burn-in. It produces
four false copy warnings in validation and detects 3/8 validation events
within 2,000 steps. The new configuration produces no copy warnings and
detects 4/8 events. Because the selected method also changes, these totals
describe the new configuration as a whole.

A separate post-selection check holds the slope width and threshold fixed.
With that same rule, adding the cutoff reduces copy warnings from 8/8 to 0/8.
Validation retains four timely events, while warning precision rises from
4/12 to 4/8. Transfer timely events increase from five to six. This descriptive
check isolates the cutoff effect without selecting another configuration.

A baseline that always warns at step 2,500 detects 2/8 original validation
events and 6/8 modulo97/127 events within 2,000 steps. Its threshold comes
from development data. At 5,000 steps, the same baseline detects 6/8 and
8/8 events, respectively. It warns on every copy run. The KK rule therefore
helps distinguish the copy controls, but the transfer timing results do not
show an advantage over that elapsed-time baseline.

The initial time threshold addresses an identifiable startup artifact. It
does not yet resolve the forecast horizon across task settings. A warning
reports a proposed future interval; it is neither a calibrated probability
nor an estimate guaranteed to contain the exact Grokking time.

## Use the Experimental Interface

Version `0.1.0.dev4` exposes the rule explicitly. Stable localization keeps
its default window of 20 and does not activate this warning automatically.

```python
from grokking_etoc.experimental import BurnInKKWarning, WarningConfig

warning_detector = BurnInKKWarning(
    WarningConfig(
        family="slope", width=5, threshold=0.05,
        warmup=10, persistence=2, horizon=20,
    ),
    burn_in_intervals=10,
)

def observe_kk(step, kk_value):
    state = warning_detector.update(step, kk_value)
    warning = state["warning"]
    if warning is not None and warning["issued_at"] == step:
        print("Warning at", warning["issued_at"])
        print("Forecast expires at", warning["expires_at"])
    return state
```

Call `observe_kk` as each measurement becomes available. The first two supplied
steps set the sampling interval. Supply integer increasing steps and KK values
in [0, 0.5]; use `None` or `NaN` for a missing measurement. No accuracy or QK
argument exists in this interface. `burn_in_until` reports the cutoff;
`retained_start` reports when the detector begins collecting its usable history.
`event_time` belongs to the signal detector and is not a predicted Grokking time.

For another sampling schedule, the cutoff and forecast horizon scale with the
interval length. This arithmetic conversion does not establish equal forecast
quality under another cadence. Keep the observation schedule fixed within a run.

## Evidence and Reproduction

The [per-run table](online_prediction_burnin_results.csv) contains all 432
method/run/horizon combinations. The [first trial](online_prediction_trial.md)
retains its original settings and results. Both trials replay recorded arrays
chronologically; neither uses newly trained models or a live blind deployment.

Workspace evidence is under `output/grokking-online-20261105/`:

- `burnin_spec.md`: frozen second-trial grid, scoring and compute scope.
- `burnin_results/selection.json`: 80 development candidates and selected settings.
- `burnin_results/evaluation.json`: forecasts, counts and acceptance checks.
- `data/scalars.npz` and `data/metadata.json`: source arrays and run provenance.
- `figures/online_warning_burnin.pdf`: four raw examples, including the copy control.
- `burnin_stages.json` and the stage manifest: execution and input/output hashes.
- `data/burnin_audit.json`: independent recomputation and prefix checks.

The independent audit passes 4,555 checks, including all 960 development
candidate/run records, 432 scored forecasts, 60 aggregate summaries, actual
trace prefixes, replacement of ignored samples, and zero-cutoff equivalence.
The library passes 171 tests. These checks establish implementation consistency;
the forecast acceptance targets still fail as reported above.

From the research workspace, run:

```bash
python -B research-harness/scripts/run_stage.py --config output/grokking-online-20261105/burnin_stages.json --stage burnin_replay
```

The research archive supplies the copy and transfer arrays. This command is
for the complete workspace, not a promise that the pip package includes every
research artifact. Users of the package supply their own step/KK stream.
