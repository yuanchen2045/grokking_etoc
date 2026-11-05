# Measurement and Timing Conventions

The library maps attention query and key vectors to coherent-state projectors.
This representation gives explicit formulas for comparing keys and for
tracking query–key changes during training. The sections below define these
measurements and the procedure that locates their changes.

## Coherent-State Representation

For a real vector x=(x0,x1,...), consecutive components form canonical coordinate
pairs. With positive scale theta, the coherent-state overlap is

    <x|y> = exp(-||x-y||^2/(4 theta) + i x^T J y/(2 theta)).

Here J consists of 2-by-2 blocks [[0,1],[-1,0]], and the default scale is
theta=sqrt(original_head_dim). The implementation retains both the magnitude and phase
of this overlap. For P_x=|x><x| and kappa=|<x|y>|^2, the squared commutator norm is

    ||[P_x,P_y]||_HS^2 = 2 kappa (1-kappa).

These overlap formulas evaluate the projector measurements in a finite Gram
matrix and avoid a truncation of the oscillator basis.

For odd D, the monitor uses L(x)=(x,0). Then (Lx)^T(Ly)=x^Ty and
||Lx-Ly||^2=||x-y||^2, so retaining theta preserves the overlap magnitude
and squared overlap kappa. Consecutive coordinates of the extended vector
define J. This construction needs no even-head-count assumption. It preserves
the Euclidean kernel scale, not invariance of the phase under arbitrary
coordinate rotations. The original even-dimensional preset stays unchanged.

The representation analyzes actual attention q/k. A custom input embedding
belongs to the model. No claim that an arbitrary remapping of q/k preserves
the original attention scores enters this implementation.

## Query–Key ETOC

For each probe and head, A_Q and A_K average the selected token projectors.
Their changes over an observation interval of length lag are

    V_X(t) = (A_X(t)-A_X(t-lag))/lag.

The local Query–Key ETOC measures the normalized commutator of these changes:

    ||[V_Q,V_K]||_HS^2 / (2 Tr(V_Q^2) Tr(V_K^2)).

The experiment preset includes all three tokens in each projector average
and uses an interval of 100 training steps. The final signal averages the
local ratios over probes and heads.

## Key–Key ETOC

The default measurement compares keys at fixed occurrence endpoints
(probe, token_position). It selects up to 4,096 unordered pairs of distinct
probes at matching positions, uniformly without replacement with a fixed
seed. Each selected pair contributes both ordered directions in every head.
The signal is the pooled linear 90th percentile of 2*kappa*(1-kappa).
Explicit pair lists select other fixed occurrence comparisons. The choice of
probes, pairs, positions, and scale defines the measurement and stays fixed
during a run.

The paper's token-representative preset compares keys at the same step. At positions
0 and 1, it selects one representative for each unique input token. Within
each head, it evaluates the projector commutator for every ordered pair of
different tokens. The final signal takes the linear 90th percentile across
all positions, heads, and pairs.

The general measurement reduces to the original preset when the endpoint
multiset, both directions, head/position weights, scale, and quantile match.
Keeping both directions matters: a linear interpolated quantile may change
when equal values receive different multiplicities.

The raw KK value lies in [0, 0.5]. Small values occur both for nearly identical
keys and for negligible coherent overlap. The online rule therefore uses a
history of rise and change-time progression rather than a low value alone.

## Numerical Evaluation

The Gram calculation starts in float64. Its roundoff estimate accounts for
the operation counts in the original implementation. A Query–Key measurement
passes when every local denominator resolves and the absolute record mean
exceeds the mean estimated error.

If this check fails, automatic mode recomputes the nonzero local ratios at
50 and 80 decimal digits. It requires absolute and relative agreement within
1e-20. A zero increment remains undefined, and failed convergence raises an
error. The monitor stores unresolved measurements as missing values.
These roundoff estimates and precision-agreement checks are numerical
diagnostics, not certified error intervals. All selected local measurements
must resolve; the implementation never improves the mean by dropping
unresolved probes or heads.

## Change-Time Estimation

At each observation step T, the fit uses all finite measurements through T.
It divides this history into two segments and represents each segment by its
mean. The selected split minimizes the sum of squared residuals, with at least
ten measurements on each side.

The implementation rescales and centers the signal to improve numerical
stability while preserving the split objective. Splits tie when their errors
differ by at most 64 machine epsilons times the total centered squared
magnitude. Among tied splits, the procedure selects the earliest.

The estimated change time is the timestamp of the first sample in the right
segment. The report also records `observed_at=T`, so the event estimate and
its observation horizon remain distinct. Loss and accuracy enter the
evaluation after the ETOC fits.

## Experimental Alert Prototype (Opt-In)

The current localization API directly checks KK < Tg < QK from the original
fits above. It never uses the following prototype's gates. The prototype
requires explicit enable_prediction=True; it is disabled by default. A
separate instantaneous-change prediction method remains future work.

The default baseline is the first pre-training KK observation. Three
consecutive later values must exceed it by 0.02 within ten observations.
The monitor retains this initial-rise evidence. For a multi-observation
baseline, the threshold is median+max(min_rise, noise_multiplier*1.4826*MAD).

The first valid KK split defines its initial change-time position. A forecast
requires a later estimate strictly more than two observation intervals beyond
that position. Five consecutive eligible estimates must span at most two
intervals. Eligibility requires gain>=0.1, a unique minimizer, an interior
split, and an event after the baseline. Either direction of the later KK
change is allowed. Missing values or cadence gaps reset consecutive checks.

QK has a separate stability window and the same gain/interior/uniqueness
checks. It supplies a response estimate, without the KK rise/progression
gates. It never changes the forecast state. The monitor retains the first
alert's event time and issuance time even if current stability fails.

These settings define an operational detector. They do not imply a probability
of future generalization from the past KK values alone: the same attention
keys may accompany different output readouts. Predictive lead and response
coverage require outcome comparisons; the [evaluation](decision_evaluation.md)
reports the available comparisons and the development history.

## Accuracy Reference and Example Data

The accuracy reference is the first of three consecutive observations at or
above 90% test accuracy. With a cadence of 100 training steps, the third
observation confirms the reference 200 steps after its onset.

Each example contains seed 6 of addition, nonzero modular multiplication, or
copy-first: 201 observations through 20,000 steps. The data include ETOCs,
losses, accuracies, and reference change-time estimates. The
[provenance record](../src/grokking_etoc/data/provenance.json) stores source
CSV hashes and exported NPZ checksums.

The [Limitations section](../README.md#limitations) states the current
one-layer scope. Model integration uses matched q/k head axes and a fixed
common set of valid positions; extractors must make any padding selection or
query/key head correspondence explicit.
