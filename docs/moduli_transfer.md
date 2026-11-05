# Grokking Across Moduli 97 and 127

These eight new runs test addition and nonzero multiplication under two
different moduli. Each task uses initialization seeds 0 and 1. All runs
complete 20,000 training steps with the original model, optimizer, ETOC
definitions and stability rules. Only the modulus and the corresponding
input/output sizes change. No run stops at a favorable interval.

All eight runs show delayed generalization, with T_g between 2,700 and
4,800 steps. Window 20 produces seven first intervals that contain T_g
and one run without confirmation. Window 30 produces six correct first
intervals and two runs without confirmation. Neither setting produces
an incorrect first interval in these eight runs.

## Learning Behavior

The reference T_g is the first of three consecutive observations with test
accuracy at least 90%. Observations occur every 100 steps, so confirmation
follows 200 steps later. The training reference uses the same rule. The
20%-to-90% duration describes how quickly held-out performance rises; it
does not determine eligibility for the interval comparison.

| Modulus | Task | Seed | Training 90% | T_g | Test 20% to 90% | Final Test Accuracy |
|---:|---|---:|---:|---:|---:|---:|
| 97 | Addition | 0 | 100 | 4,800 | 1,600 | 100.00% |
| 97 | Addition | 1 | 100 | 3,000 | 2,000 | 100.00% |
| 97 | Multiplication | 0 | 100 | 2,700 | 1,900 | 100.00% |
| 97 | Multiplication | 1 | 100 | 3,400 | 1,600 | 100.00% |
| 127 | Addition | 0 | 200 | 4,600 | 4,000 | 100.00% |
| 127 | Addition | 1 | 100 | 2,900 | 2,400 | 100.00% |
| 127 | Multiplication | 0 | 100 | 3,000 | 2,300 | 100.00% |
| 127 | Multiplication | 1 | 100 | 3,300 | 3,000 | 99.99% |

For comparison, the original sixteen modulo113 runs take 800–5,800 steps
(median 2,700) to move from sustained 20% to sustained 90% test accuracy.
Modulo47 addition seed1 takes 23,500 steps. The other three modulo47 runs
do not reach the test reference within 40,000 steps. Thus the modulo47
experiment includes one slow delayed-generalization case and three
unobserved references, rather than four established non-Grokking cases.

## Stable Interval Results

A window requires 10, 20 or 30 consecutive ordered estimates, with each
change-time estimate varying by at most two observation intervals. These
settings span 900, 1,900 and 2,900 steps at the present recording cadence.
The underlying two-mean split fit remains unchanged. These experiments
explicitly compare all three windows. Version `0.1.0.dev3` subsequently adopts
20 as the default, with 30 available as an option.

Every observed T_g enters the comparison. The low-test-accuracy plateau
diagnostic is descriptive and does not exclude any run. The first interval
means the bounds at the first confirmation. A later successful interval
does not replace an unsuccessful first one. No confirmation means the
stability rule does not produce an interval within the recorded history.

| Modulus | Window | First Contains T_g | First Misses T_g | No Confirmation | Any Confirmed Episode Contains T_g |
|---|---:|---:|---:|---:|---:|
| 97 | 10 | 2/4 | 2/4 | 0/4 | 3/4 |
| 97 | 20 | 3/4 | 0/4 | 1/4 | 3/4 |
| 97 | 30 | 2/4 | 0/4 | 2/4 | 2/4 |
| 127 | 10 | 4/4 | 0/4 | 0/4 | 4/4 |
| 127 | 20 | 4/4 | 0/4 | 0/4 | 4/4 |
| 127 | 30 | 4/4 | 0/4 | 0/4 | 4/4 |
| Combined | 10 | 6/8 | 2/8 | 0/8 | 7/8 |
| Combined | 20 | 7/8 | 0/8 | 1/8 | 7/8 |
| Combined | 30 | 6/8 | 0/8 | 2/8 | 6/8 |

The last column checks all recorded confirmations retrospectively. It is
not a stopping rule or a prediction of a future T_g.

| Modulus | Task | Seed | T_g | Window 20: First Bounds, Outcome and Confirmation | Window 30: First Bounds, Outcome and Confirmation |
|---:|---|---:|---:|---|---|
| 97 | Addition | 0 | 4,800 | [3,600, 5,800]; inside; confirmed 9,900 | [3,600, 5,600]; inside; confirmed 10,900 |
| 97 | Addition | 1 | 3,000 | [2,700, 3,600]; inside; confirmed 9,900 | [2,600, 3,600]; inside; confirmed 10,900 |
| 97 | Multiplication | 0 | 2,700 | No confirmation | No confirmation |
| 97 | Multiplication | 1 | 3,400 | [3,300, 4,800]; inside; confirmed 10,000 | No confirmation |
| 127 | Addition | 0 | 4,600 | [3,600, 5,600]; inside; confirmed 9,100 | [3,600, 5,600]; inside; confirmed 10,100 |
| 127 | Addition | 1 | 2,900 | [2,400, 3,700]; inside; confirmed 6,800 | [2,300, 3,700]; inside; confirmed 7,800 |
| 127 | Multiplication | 0 | 3,000 | [2,600, 3,700]; inside; confirmed 10,000 | [2,500, 3,700]; inside; confirmed 11,000 |
| 127 | Multiplication | 1 | 3,300 | [2,700, 4,700]; inside; confirmed 7,300 | [2,800, 4,700]; inside; confirmed 8,300 |

| Window | Active and Contains T_g at 20k | Active and Misses T_g | No Active Interval at 20k |
|---:|---:|---:|---:|
| 10 | 5/8 | 0/8 | 3/8 |
| 20 | 5/8 | 0/8 | 3/8 |
| 30 | 5/8 | 0/8 | 3/8 |

An episode closes when estimates drift, ordering breaks, or measurements
become unavailable. Consequently, a historical successful interval does
not imply that the library still reports an active interval at step 20,000.

Window 20 retains more confirmed runs than window 30 in this experiment.
The lost case at window 30 is modulo97 multiplication seed1. Modulo97
multiplication seed0 has no confirmed interval under either setting.
All four modulo127 runs succeed under all three settings. These results
support testing the method on delayed-generalization runs beyond the
original modulus, while showing a coverage cost from longer persistence.

Every first confirmation in this experiment occurs after T_g. Therefore
these results evaluate localization, not advance prediction. The 20,000
steps specify how much data this experiment collects; the library still
confirms intervals when its stability criterion holds, without waiting
for a prescribed training endpoint.

## Reproduction

The model has one pre-LN block, four 32-dimensional attention heads, model
width 128 and feedforward width 512. Full-batch AdamW uses learning rate
0.001, betas (0.9, 0.98), epsilon 1e-8 and weight decay 1. The split uses
30% training examples with data seed 0. All measurements use 64 fixed
held-out probes with probe seed 2026, lag 100 and theta=sqrt(32).

From the repository root:

```bash
python examples/train_modular.py --modulus 97 --tasks addition multiplication --seeds 0 1 --steps 20000 --output artifacts/mod97
python examples/train_modular.py --modulus 127 --tasks addition multiplication --seeds 0 1 --steps 20000 --output artifacts/mod127
```

Each run saves its configuration, train/test/probe inputs, learning and
ETOC measurements, q/k history, model and optimizer checkpoint, interval
reports and artifact hashes. The review verifies these hashes and
recomputes all 24 localization reports from the saved scalar traces.
Learning diagnostics use only step and train/test accuracy; the combined
diagnosis is saved before the ETOC interval comparison.

This experiment compares two seeds per task under a fixed training setup.
Its results describe these runs. The subsequent default change to 20 uses
these comparisons; the reported evaluations keep their original settings.
Online prediction remains a separate development stage.
