# Online Grokking Warning Trial

Rapid KK changes identify activity during training, but this trial does
not establish reliable prediction of approaching Grokking. The selected
rule warns in 12/12 within-task validation runs: three warnings correctly
precede Grokking within 2,000 steps, four are too early, one is late, and
four are copy-task false warnings. Its 25% warning precision and 37.5%
event coverage fall below the specified acceptance targets.

Version `0.1.0.dev4` includes the tested detector as an explicit experimental
interface. Stable localization keeps its default window of 20. The warning
methods use no QK values, accuracy labels or fitted two-mean change times.

## What Counts as a Prediction

A warning predicts that an observed Grokking event occurs strictly after
issuance and within the next 20 observation intervals. At the recorded
cadence of 100 steps, this means the next 2,000 steps. Event time T_g is
the first of three consecutive test-accuracy observations at least 90%.
The third observation confirms the reference; only evaluation uses it.

- Precision: correct warnings divided by resolved warnings.
- Coverage: correctly warned events divided by observed Grokking events.
- A warning that expires before T_g is too early; one at/after T_g is late.
- Copy controls have no delayed-generalization event, so their warnings are false.
- An arithmetic run without T_g is right-censored. Its warning becomes false
  only after expiry plus two confirmation observations. Otherwise it remains unresolved.

The primary analysis has no unresolved warning outcomes. A missing arithmetic
reference does not establish that the task never Groks. It only permits
checking a particular expired forecast when sufficient follow-up exists.

## Candidate Methods

Sixteen configurations compare four methods, widths 5/10 and normalized
thresholds 0.02/0.05. Normalize by the fixed KK bound 0.5; never normalize
by a run's future maximum. Each method needs ten consecutive valid warmup
observations and two qualifying scores. Missing samples or cadence gaps
restart local histories and persistence. Only the first warning counts.

| Method | Score Available at the Current Observation |
|---|---|
| Trailing slope | Absolute least-squares slope over the last w values, multiplied by (w−1)/0.5 |
| Adjacent means | Absolute difference between the most recent w-point mean and preceding w-point mean, divided by 0.5 |
| Fast/slow EWMA | Absolute difference between moving averages with spans w and 4w, divided by 0.5 |
| Local slope peak | The slope score stops increasing and then declines; issuance waits for that next observation |

The [NIST EWMA definition](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)
supplies the weighted-average recursion. This trial initializes both averages
at the first segment value and compares two memory lengths; its thresholds
come from the stated development selection, not a theoretical false-alarm bound.

An online detector knows the current slope. It does not know whether a
future slope will be larger. Local-peak confirmation therefore distinguishes
`event_time` (the preceding score timestamp) from `issued_at` (when its
decline is observed). Neither timestamp estimates T_g itself.

## Selection and Validation

Development uses modulo113 addition/multiplication seeds 0–3 and copy seeds
0–3: eight observed events and four controls. Select the largest development
F1, then fewer control warnings, higher precision, higher coverage, and fixed
configuration order. The resulting configuration is frozen before evaluation
on modulo113 seeds 4–7 and copy seeds 4–7. All twelve modulo97/127/47 runs
form the transfer evaluation. No evaluation outcome changes the selected rule.

These are chronological replays of familiar stored traces, with settings
selected on a separate subset. They are not a blinded prospective trial.

| Family | Development-Selected Width | Threshold | Correct Warnings / All Warnings | Event Coverage |
|---|---:|---:|---:|---:|
| slope | 5 | 0.05 | 3/12 | 3/8 |
| mean_shift | 10 | 0.02 | 6/12 | 6/8 |
| ewma_gap | 5 | 0.02 | 2/12 | 2/8 |
| slope_peak | 5 | 0.05 | 3/12 | 3/8 |

The primary selection is adjacent means with width 10 and threshold 0.02.
This means a raw KK mean difference of at least 0.01 at two observations.
Both ten-point windows must exist, so its earliest issuance is step 2,000
for this recording schedule. Actual primary warnings lie at 2,000–2,200.

| Evaluation Group | Observed Events | Correct Warnings / Resolved Warnings | Precision | Event Coverage | Median Lead for Correct Warnings |
|---|---:|---:|---:|---:|---:|
| Development | 8 | 6/12 | 50.0% | 6/8 | 1,300.0 steps |
| Withheld original seeds + copy controls | 8 | 3/12 | 25.0% | 3/8 | 900 steps |
| Mod97/127 | 8 | 6/8 | 75.0% | 6/8 | 950.0 steps |
| Mod47 | 1 | 0/4 | 0.0% | 0/1 | — steps |
| All transfer runs | 9 | 6/12 | 50.0% | 6/9 | 950.0 steps |

The modulo97/127 successes lead T_g by 600–1,400 steps, median 950.
Modulo47 contributes one warning 25,100 steps before its eventual T_g
and three expired warnings in runs without an observed reference. Those
four forecasts all fail the 2,000-step claim.

## Comparison with Training Time Alone

A clock baseline selects an issuance time from 1,000/1,500/2,000/2,500/
3,000/4,000/5,000 steps using development data only. It selects 2,500.
The earliest baseline always warns at the tenth observation, step 900.

| Method | Validation Precision | Validation Coverage | Transfer Precision | Transfer Coverage |
|---|---:|---:|---:|---:|
| primary | 25.0% | 3/8 | 50.0% | 6/9 |
| early_rise_ablation | 25.0% | 3/8 | 50.0% | 6/9 |
| earliest | 25.0% | 3/8 | 16.7% | 2/9 |
| clock | 16.7% | 2/8 | 50.0% | 6/9 |
| rise_clock | 16.7% | 2/8 | 50.0% | 6/9 |

The selected signal rule improves validation F1 from 0.20 to 0.30, but
matches the clock baseline on transfer F1 (0.5714). All 36 runs satisfy
the fixed early-rise gate: KK exceeds its initial value by more than 0.02
for three observations within the first ten post-baseline observations.
Adding that gate changes no warning outcome. In particular, the eight
copy controls also exhibit the initial rise.

Without an expiry, 24/25 observed arithmetic events receive an earlier
warning. That number is misleading as a timing prediction: the same rule
warns on every copy control and nearly always issues near step 2,000.

## Forecast-Horizon Sensitivity

The same frozen first-warning times give the following counts. These
predeclared horizons do not select a replacement primary horizon.

| Horizon | Validation Precision | Validation Coverage | Transfer Precision | Transfer Coverage |
|---|---:|---:|---:|---:|
| 10 observations (1,000 steps) | 16.7% | 2/8 | 33.3% | 4/9 |
| 20 observations (2,000 steps) | 25.0% | 3/8 | 50.0% | 6/9 |
| 50 observations (5,000 steps) | 58.3% | 7/8 | 66.7% | 8/9 |

## Use the Experimental Interface

Install the local library, then feed one KK observation at a time:

```python
from grokking_etoc.experimental import OnlineKKWarning, WarningConfig

detector = OnlineKKWarning(WarningConfig(
    family="mean_shift", width=10, threshold=0.02, horizon=20,
))
last_warning = None
for step, kk in measurements:  # Your chronological (training_step, KK) records.
    result = detector.update(step, kk)
    if result["warning"] is not None and last_warning is None:
        last_warning = result["warning"]
        print(last_warning["issued_at"], last_warning["expires_at"])
```

This returns the tested experimental warning, not a confidence estimate.
`warning=None` means no warning so far. A warning retains its first issuance
and expiry even after later observations; it does not silently renew.
The caller evaluates whether its predicted event actually occurs. This
object is independent of `monitor.localize_stable()` and the earlier
`enable_prediction=True` prototype.

## Interpretation and Next Hypothesis

The four methods mostly detect common initial KK dynamics. The two-window
method issues close to its first eligible observation, and a clock gives
the same transfer counts. These measurements do not establish that the
largest early change identifies the later onset of generalization.

A next experiment could distinguish the initial rise/decay from a later
change after a quiet interval. That is a new hypothesis, not a validated
fix. It needs a separately specified rule and evaluation on new runs.

The predefined acceptance targets require at least 75% warning precision,
50% event coverage, no validation-copy warnings, and improvement over
both clock baselines; transfer must meet the precision/coverage targets.
**The current rule fails acceptance.** No parameter is retuned afterward.

## Full Outcomes and Checks

The [per-run CSV](online_prediction_results.csv) preserves all methods,
three horizons, first issuances, event references, expiries, and outcomes.
Data preparation verifies all 36 traces without smoothing or interpolation.
Sixteen synthetic tests check formulas, missing data, peak confirmation,
prefix invariance, future-suffix replacement and scoring boundaries.
An independent audit recomputes all 540 outcomes and selection rankings;
it verifies actual-trace prefixes and stage/source/artifact hashes.

| Run | Split | T_g | First Warning | Lead | Outcome at 2,000 Steps |
|---|---|---:|---:|---:|---|
| mod113_addition_seed0 | development | 2,700 | 2,100 | 600 | hit |
| mod113_addition_seed1 | development | 5,500 | 2,200 | 3,300 | premature |
| mod113_addition_seed2 | development | 3,900 | 2,100 | 1,800 | hit |
| mod113_addition_seed3 | development | 3,800 | 2,100 | 1,700 | hit |
| mod113_addition_seed4 | validation | 1,900 | 2,000 | -100 | late |
| mod113_addition_seed5 | validation | 5,700 | 2,100 | 3,600 | premature |
| mod113_addition_seed6 | validation | 6,500 | 2,100 | 4,400 | premature |
| mod113_addition_seed7 | validation | 4,800 | 2,100 | 2,700 | premature |
| mod113_multiplication_seed0 | development | 3,700 | 2,100 | 1,600 | hit |
| mod113_multiplication_seed1 | development | 4,500 | 2,200 | 2,300 | premature |
| mod113_multiplication_seed2 | development | 3,200 | 2,200 | 1,000 | hit |
| mod113_multiplication_seed3 | development | 3,000 | 2,000 | 1,000 | hit |
| mod113_multiplication_seed4 | validation | 3,200 | 2,000 | 1,200 | hit |
| mod113_multiplication_seed5 | validation | 2,100 | 2,000 | 100 | hit |
| mod113_multiplication_seed6 | validation | 4,700 | 2,200 | 2,500 | premature |
| mod113_multiplication_seed7 | validation | 2,900 | 2,000 | 900 | hit |
| copy_seed0 | development | — | 2,000 | — | control_false |
| copy_seed1 | development | — | 2,000 | — | control_false |
| copy_seed2 | development | — | 2,000 | — | control_false |
| copy_seed3 | development | — | 2,000 | — | control_false |
| copy_seed4 | validation | — | 2,000 | — | control_false |
| copy_seed5 | validation | — | 2,000 | — | control_false |
| copy_seed6 | validation | — | 2,000 | — | control_false |
| copy_seed7 | validation | — | 2,000 | — | control_false |
| mod97_addition_seed0 | transfer | 4,800 | 2,200 | 2,600 | premature |
| mod97_addition_seed1 | transfer | 3,000 | 2,100 | 900 | hit |
| mod97_multiplication_seed0 | transfer | 2,700 | 2,100 | 600 | hit |
| mod97_multiplication_seed1 | transfer | 3,400 | 2,000 | 1,400 | hit |
| mod127_addition_seed0 | transfer | 4,600 | 2,100 | 2,500 | premature |
| mod127_addition_seed1 | transfer | 2,900 | 2,100 | 800 | hit |
| mod127_multiplication_seed0 | transfer | 3,000 | 2,000 | 1,000 | hit |
| mod127_multiplication_seed1 | transfer | 3,300 | 2,200 | 1,100 | hit |
| mod47_addition_seed0 | transfer | — | 2,200 | — | censored_false |
| mod47_addition_seed1 | transfer | 27,200 | 2,100 | 25,100 | premature |
| mod47_multiplication_seed0 | transfer | — | 2,000 | — | censored_false |
| mod47_multiplication_seed1 | transfer | — | 2,000 | — | censored_false |
