# Measurement and Timing Conventions

The library maps attention query and key vectors to coherent-state projectors.
The resulting overlaps define the Query–Key and Key–Key ETOCs below. The
[experiment manifest](paper_experiments.md) fixes the paper's measurement and
training settings; [model integration](model_integration.md) explains how to
supply actual query/key arrays.

## Coherent-State Representation

For a real vector `x=(x0,x1,...)`, consecutive coordinates form canonical
pairs. With positive scale `theta`, the coherent-state overlap is

```text
<x|y> = exp(-||x-y||² / (4 theta) + i xᵀ J y / (2 theta)).
```

`J` consists of 2-by-2 blocks `[[0,1],[-1,0]]`; the default is
`theta=sqrt(original_head_dim)`. The implementation retains the overlap's
magnitude and phase. For `P_x=|x><x|` and `kappa=|<x|y>|²`,

```text
||[P_x, P_y]||²_HS = 2 kappa (1-kappa).
```

Finite Gram matrices evaluate these projector expressions without truncating
an oscillator basis. For odd dimension, the monitor uses `L(x)=(x,0)` and
retains the original `theta`. Dot products and Euclidean distances, hence
overlap magnitudes, are preserved. Consecutive extended coordinates define
`J`. Keep this coordinate pairing fixed across observations, since it defines
the phase used in the projector calculation.

## Query–Key ETOC

For each probe and head, `A_Q` and `A_K` average the selected token projectors.
Their changes across a fixed observation interval are

```text
V_X(t) = (A_X(t) - A_X(t-lag)) / lag.
```

The local normalized commutator is

```text
||[V_Q, V_K]||²_HS / (2 Tr(V_Q²) Tr(V_K²)).
```

The final signal averages local ratios over probes and heads. The paper uses
all three token positions and `lag=100` training steps. A zero increment has
an undefined ratio; in particular, there is no temporal QK value at step 0.

## Key–Key ETOC

The paper's `token_representatives` setting compares keys at the same training
step. At positions 0 and 1, it selects one representative of each unique input
token. Within each head, every ordered pair of distinct tokens contributes
`2*kappa*(1-kappa)`. The signal is the pooled linear 90th percentile across
positions, heads, and pairs. Repeated occurrences of each token must yield
the same key for this representation.

For general model integration, the default compares fixed occurrence endpoints
`(probe, token_position)`. It uniformly samples up to 4,096 unordered pairs of
distinct probes at matching positions without replacement, using a fixed
seed. Every pair contributes both directions in each head. Explicit endpoint
pairs can select other comparisons. Probes, positions, pairs, and scale must
remain fixed during training.

Raw KK lies in [0, 0.5]; both nearly identical keys and negligible coherent
overlap can yield small values. The online warning rule tracks changes in this
signal over recent observations.

## Numerical Evaluation

The Gram calculation starts in float64. Its roundoff estimate accounts for
operation counts. A QK measurement passes when every local denominator
resolves and the absolute record mean exceeds the mean estimated error.

Otherwise, automatic mode recomputes nonzero local ratios at 50 and 80 decimal
digits, requiring absolute and relative agreement within 1e-20. A zero
increment remains undefined; failed convergence raises an error. The monitor
stores unresolved measurements as missing values.

## Change-Time Estimation

At horizon `T`, each fit uses all finite observations through `T`. It divides
them into two constant-mean segments and minimizes their summed squared
residuals, requiring at least ten measurements on each side. The signal is
rescaled and centered for numerical stability without changing this objective.

Splits tie when errors differ by at most 64 machine epsilons times the total
centered squared magnitude. The earliest tied split wins. Its timestamp is
the first sample in the right segment; `observed_at` separately records the
available observation horizon.

[Localization](localization.md) compares these fitted times with the Grokking
reference from test accuracy. [Online prediction](online_prediction.md) tracks
the most recent five KK samples and issues a warning when their fitted change
passes the threshold at two consecutive checks.
