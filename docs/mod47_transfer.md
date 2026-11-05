# Modulo47 Transfer Test

This test changes the task modulus while preserving the model, optimizer and
ETOC definitions. It checks whether the stability rule transfers beyond the
original modulo113 runs. Windows10,20,30 all use the same tolerance of two
observation intervals; no setting is selected using the new outcomes.

## Setup

Two initialization seeds,0 and1, run each task. The model has one pre-LN
Transformer block, four32-dimensional heads, model width128 and a512-wide
ReLU feedforward block. Training uses full-batch AdamW at learning rate0.001,
betas(0.9,0.98), epsilon1e-8 and weight decay1 on every parameter. The learning
rate stays constant. ETOCs use64 fixed held-out probes and observations every
100 steps. The model handles the embedding; measurements use its actual q/k.

| Task | Input Domain | Training / Test Examples | Output Classes |
|---|---|---:|---:|
| Addition mod47 | Operands0–46 | 662 / 1,547 | 47 |
| Nonzero multiplication mod47 | Operands1–46 | 634 / 1,482 | 46 |

The separator token is47 and the vocabulary has48 entries. The30% split and
probe choices use the same fixed seed conventions as the original experiments.
KK uses the original token-representative p90; QK uses temporal differences of
all three token projectors, with lag100 and theta=sqrt(32).

The primary budget is20k steps. After both addition runs finish without a test
reference, a secondary test extends **all four** runs to40k, retaining their
exact model, optimizer, RNG and recorded prefixes. No hyperparameters change,
and no run stops when a favorable interval appears. Both endpoints are
reported;40k is the experiment's data-collection budget, not a condition for
confirming an interval.

## Results

The reference is the first of three consecutive test-accuracy measurements at
or above90%,100 steps apart. Its confirmation requires the third observation.
All four runs reach the corresponding training threshold at step100.

| Task | Seed | Test Accuracy at20k | Test Accuracy at40k | Test Reference Tg |
|---|---:|---:|---:|---:|
| Addition | 0 | 11.18% | 17.52% | Not reached within40k |
| Addition | 1 | 61.80% | 95.41% | 27,200; confirmed27,400 |
| Multiplication | 0 | 18.29% | 20.31% | Not reached within40k |
| Multiplication | 1 | 29.01% | 34.48% | Not reached within40k |

No run supplies a test reference within20k. By40k, addition seed1 supplies one,
with a27,100-step gap after the training threshold. The other three runs have
no test reference, so interval membership remains unresolved for them. This
does not establish that they never generalize with further training.

For addition seed1, the first stable interval is **[3,400,4,000]** under every
window setting:

| Window | First Confirmation | Episode Closes | Contains Tg=27,200? |
|---|---:|---:|---|
| 10 | 14,000 | 25,000 | No |
| 20 | 15,000 | 25,000 | No |
| 30 | 16,000 | 25,000 | No |

No later confirmed episode contains Tg under these settings. The first
episode's `at_confirmation` status is unresolved because Tg is not yet
available. After the reference arrives, `first.status` becomes outside.
At40k there is no active interval, so the top-level status is unresolved;
the historical failure remains visible in `first`.

Thus none of the three settings reproduces successful localization for the
one new run with an observed reference. The other three runs are unresolved,
not three additional interval failures. Counts from the original sixteen
modulo113 runs do not establish a success rate for this new setting.

## What This Changes

A longer stability window delays confirmation and improves the first bracket
count in the original replay. Here, however, the wrong interval persists for
many observations. Increasing the window from10 to30 delays its confirmation
but leaves its endpoints unchanged. Stability alone does not identify which
signal change corresponds to delayed generalization.

In this case, the KK estimate precedes Tg, while the QK estimate also precedes
Tg and fails to supply an upper bound. Further detector work must distinguish
early training changes from the QK response associated with generalization.
The current implementation preserves the original estimator and reports this
case; it adds no rule fitted to exclude it. These experiments explicitly use
windows10/20/30. The default at data collection is10; version `0.1.0.dev3`
later adopts20. This changes no recorded interval in this report.

## Reproduction and Integrity

```bash
python examples/train_modular.py --modulus 47 --tasks addition multiplication --seeds 0 1 --steps 20000 --output artifacts/mod47_20k
python examples/train_modular.py --modulus 47 --tasks addition multiplication --seeds 0 1 --steps 40000 --resume-parent artifacts/mod47_20k --output artifacts/mod47_40k
```

Outputs include metrics.csv, qk_history.npz, inputs.npz, checkpoint.pt,
monitor.json, localization.json and checksum summaries for every run. The
continuation checks source artifacts, configuration, inputs, probe identities,
recomputed ETOCs and q/k at the checkpoint boundary before resuming. The
checkpoint contains the model, optimizer and RNG states.

For the reported experiment, all four40k runs preserve their20k metrics and
q/k prefixes exactly. A separate200+100-step resume control matches a
continuous300-step run:62 model/optimizer/RNG tensors, the entire q/k history,
metrics and localization are equal. All reported localization outputs are
recomputed independently from their saved scalar traces.
