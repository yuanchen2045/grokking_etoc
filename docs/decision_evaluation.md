# Online Decision Evaluation

This page records the earlier experimental alert prototype. Prediction is
disabled by default in version 0.1.0.dev1. The current workflow performs
[localization](localization.md) independently, using the original change-time
definition. The prototype is not the future instantaneous-change detector.

We replay all 24 existing experiments in chronological order with the same
decision settings: eight addition runs, eight multiplication runs, and eight
copy-first controls. Each run spans 20,000 steps with observations every 100
steps. Every decision sees only its observed ETOC prefix. Accuracy enters
after replay to evaluate alert timing and localization.

## Paper Localization Result

At the 10,000-step horizon, the original change-time estimator places
the generalization reference strictly between the Key–Key and Query–Key
change times in **15/16 runs**: 7/8 addition and 8/8 multiplication.
The library reproduces all of these original estimates. Addition seed 4
is the exception: KK=2,700, reference=1,900, QK=2,500.

The online decision rule adds separate gates. Its scores answer different
questions and do not replace the paper's localization result:

| Quantity | Criterion | Result |
|---|---|---:|
| Original localization at 10k | KK change time < reference < QK change time | 15/16 |
| Localization with the new gates at 10k | Original interval plus current rise/progression/stability gates | 13/16 |
| Prospective alert timing | First alert issuance < reference | 6/16 |

At 10k, the new gates exclude multiplication seed 1 because its recent KK
estimates fail stability, and multiplication seed 6 because its recent QK
estimates span 500 steps, above the 200-step tolerance. Both runs satisfy
the original localization criterion. These operational gates are additions
to the library, not part of the original experimental definition.

An estimate formed at horizon T may locate a change earlier than T. The
time of that change and the time when an online alert becomes available
therefore have separate meanings.

The horizon also matters: refitting the full history through 20,000 steps
gives 10/16 raw brackets (addition 4/8, multiplication 6/8), as some KK splits
move to later changes. The 15/16 result refers to the 10,000-step horizon.
The [localization audit](localization_audit.json) verifies source checksums
and recomputes all 64 KK/QK fits at these two horizons against the archive.

## Alerts and Lead Time

The generalization reference is the first of three consecutive observations
with test accuracy at least 90%. An early alert must have `issued_at` strictly
before this reference. An estimated change time before the reference does not
by itself count as an early alert.

| Task | Runs | Any Alert | Early Alert | Alert at or After Reference | No Alert |
|---|---:|---:|---:|---:|---:|
| Addition | 8 | 8 | 4 | 4 | 0 |
| Multiplication | 8 | 8 | 2 | 6 | 0 |
| Copy-First Control | 8 | 0 | — | — | 8 |

All 16 arithmetic runs eventually receive an alert, and six receive it before
the reference. Their leads are 100, 600, 800, 1,000, 1,400, and 2,700 steps.
The copy controls reach both training and test accuracy thresholds at step
100; they do not exhibit the delayed generalization of the arithmetic runs.
The rule issues no alert on these eight controls.

| Task | Seed | Reference | First Alert Issued | Change Estimate at Alert | Lead |
|---|---:|---:|---:|---:|---:|
| Addition | 0 | 2,700 | 4,000 | 2,700 | -1,300 |
| Addition | 1 | 5,500 | 4,100 | 2,700 | 1,400 |
| Addition | 2 | 3,900 | 4,800 | 3,400 | -900 |
| Addition | 3 | 3,800 | 3,800 | 2,500 | 0 |
| Addition | 4 | 1,900 | 3,000 | 1,600 | -1,100 |
| Addition | 5 | 5,700 | 4,900 | 3,600 | 800 |
| Addition | 6 | 6,500 | 3,800 | 2,500 | 2,700 |
| Addition | 7 | 4,800 | 3,800 | 2,400 | 1,000 |
| Multiplication | 0 | 3,700 | 4,800 | 3,400 | -1,100 |
| Multiplication | 1 | 4,500 | 3,900 | 2,500 | 600 |
| Multiplication | 2 | 3,200 | 3,900 | 2,600 | -700 |
| Multiplication | 3 | 3,000 | 2,900 | 1,300 | 100 |
| Multiplication | 4 | 3,200 | 4,000 | 2,700 | -800 |
| Multiplication | 5 | 2,100 | 3,300 | 1,700 | -1,200 |
| Multiplication | 6 | 4,700 | 4,900 | 3,500 | -200 |
| Multiplication | 7 | 2,900 | 4,400 | 3,000 | -1,500 |

## Response Windows

With the additional online gates, at step 10,000, 13 of the 16 arithmetic runs have currently stable, ordered
Key–Key and Query–Key estimates; all 13 intervals contain the reference.
At step 20,000, ten runs satisfy those gates, and all ten intervals contain
the reference. The remaining runs have unresolved current intervals. A short
period of stable estimates need not persist as the observation horizon grows.

The **first** Query–Key stability confirmation gives an event estimate after
the reference in only 7/16 arithmetic runs. Thus, first confirmation alone
does not establish a reliable upper bound. The API exposes later revisions
and loss of stability. Query–Key also reports changes in the copy task, which
is why it has a separate response state and never triggers the forecast.

## Settings and Development History

The evaluated rule uses one pre-training baseline observation, a rise greater
than 0.02 for three consecutive observations within the next ten, and five
consecutive eligible change-time fits. Eligible fits have gain at least 0.1,
a unique minimum, and an interior split. Their times span at most 200 steps.
The Key–Key estimate must also progress strictly more than 200 steps beyond
its first valid split estimate. Each segment needs ten finite measurements.

An initial implementation uses a ten-record median baseline and requires
positive, currently elevated Key–Key values at alert time. It produces zero
alerts on these runs. Inspection shows that the baseline includes the initial
rise and that the later Key–Key change often points downward. The implemented
revision separates the early-rise evidence from the later stable change.
It uses one setting across all seeds and tasks, with no parameter sweep.

These experiments inform development of the rule. Their scores describe
the existing runs and do not calibrate a success probability for a new task.
The continuous-input example checks API integration and odd dimensions;
it is separate from this grokking evaluation. The archived traces use the
paper's token-representative KK preset, rather than the new generic pair sample.

The [machine-readable results](decision_evaluation.json) contain all settings,
run-level results, and source checksums. The [method guide](method.md) defines
the measurements and decision conventions.
