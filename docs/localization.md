# Grokking Interval Confirmation

This guide documents the original fixed-horizon analysis. For the default
workflow that confirms intervals as the estimates stabilize, see
[Stable Localization](stable_localization.md). It requires no fixed horizon
and preserves this same underlying two-mean estimator.

At a selected training horizon T, fit the Key–Key and Query–Key ETOC histories
separately. Each fit minimizes the sum of squared residuals around two segment
means, with at least ten finite measurements per segment. The change time is
the first training step in the right segment. Among numerically tied minima,
the original estimator chooses the earliest split.

Given an independent Grokking time Tg, test the strict relation:

$$
T^{\mathrm{KK}}(T) < T_g < T^{\mathrm{QK}}(T)
$$

No accuracy values select either split. No additional gain, sign, rise,
stability, or boundary gate filters the original fits. The horizon T is an
input to the analysis, not a time selected to maximize successful brackets.

## Reference Time

Supply `grokking_time` directly, or supply `test_accuracy`. The paper replay
uses the first of three consecutive observations with test accuracy >= 0.9,
sampled 100 steps apart. All three must be available by the horizon. Thus an
onset at 6,500 requires observations through 6,700 for confirmation.

The accuracy reference describes the time of generalization under this rule.
Evidence that it represents grokking also requires the task's training/test
delay. In particular, the copy-first control reaches training and test
thresholds together. It should not receive a grokking label solely because
its test accuracy crosses 90%.

## Reproduced Paper Results

Run `python -m grokking_etoc.check_paper --horizon 10000` after installation.
The bundled traces are original measurements, not regenerated training runs.

| Task | Seed | KK Time | Tg | QK Time | Inside |
|---|---:|---:|---:|---:|---|
| Addition | 0 | 2,600 | 2,700 | 3,400 | Yes |
| Addition | 1 | 4,700 | 5,500 | 6,700 | Yes |
| Addition | 2 | 3,300 | 3,900 | 4,600 | Yes |
| Addition | 3 | 2,400 | 3,800 | 4,900 | Yes |
| Addition | 4 | 2,700 | 1,900 | 2,500 | No |
| Addition | 5 | 3,700 | 5,700 | 7,000 | Yes |
| Addition | 6 | 4,600 | 6,500 | 8,300 | Yes |
| Addition | 7 | 4,500 | 4,800 | 5,700 | Yes |
| Multiplication | 0 | 3,400 | 3,700 | 4,400 | Yes |
| Multiplication | 1 | 2,600 | 4,500 | 6,000 | Yes |
| Multiplication | 2 | 2,500 | 3,200 | 4,400 | Yes |
| Multiplication | 3 | 2,500 | 3,000 | 5,000 | Yes |
| Multiplication | 4 | 2,700 | 3,200 | 3,400 | Yes |
| Multiplication | 5 | 1,800 | 2,100 | 2,700 | Yes |
| Multiplication | 6 | 3,600 | 4,700 | 6,100 | Yes |
| Multiplication | 7 | 2,500 | 2,900 | 3,000 | Yes |

Total: **15/16**, with addition 7/8 and multiplication 8/8. Addition seed 4
remains the original exception; the implementation does not drop it.

At a 20,000-step horizon, the original full-history fits yield **10/16**
(addition 4/8, multiplication 6/8). Some KK splits move to later changes.
The command accepts `--horizon 20000` to reproduce that result separately.

## Returned Status

- `inside`: all three times exist and satisfy the strict inequality.
- `outside`: all three exist, but the strict inequality fails, including
  equality and reversed KK/QK bounds.
- `unresolved`: a change-time fit or the reference is unavailable.

With no reference, the API still returns the fit diagnostics and an ordered
candidate interval when available. It leaves interval membership unresolved.
Future references and accuracy confirmations beyond the cutoff do not enter
the comparison. A requested horizon beyond the available ETOC history raises
an error rather than implying observations that do not exist.

## Separation from Prediction

The two-mean fit can be recomputed as training proceeds. It nevertheless needs
observations after its estimated split, so the split time is not the time of
online detection. This module confirms interval membership at a stated
horizon. It neither issues an early warning nor invokes the experimental
prediction module.

The earlier prototype requires explicit `enable_prediction=True`. Its results
remain in the [historical evaluation](decision_evaluation.md). A new causal
predictor and its false-alarm/lead-time evaluation form a separate task.
