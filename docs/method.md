# Measurement and Timing Conventions

The library maps attention query and key vectors to coherent-state projectors.
The resulting overlaps define the Query–Key and Key–Key ETOCs below. The
[experiment manifest](paper_experiments.md) fixes the paper's measurement and
training settings; [model integration](model_integration.md) explains how to
supply actual query/key arrays.

The paper writes each input token vector as $x_i\in\mathbb{R}^{d_{\mathrm{in}}}$
and stacks the vectors into one sequence matrix
$\mathbf{x}=[x_1^\top;\ldots;x_S^\top]\in\mathbb{R}^{S\times d_{\mathrm{in}}}$.
The fixed probe set is $\mathcal{P}\subset\mathbb{R}^{S\times d_{\mathrm{in}}}$,
with $N=|\mathcal{P}|$. There are $S$ token positions and $H$
attention heads; $d_h$ is the query/key head dimension. The query/key array axes
`[probe, head, token, head_dim]` therefore correspond to $[N,H,S,d_h]$.

## Coherent-State Representation

For real query and key vectors $q,k$, consecutive coordinates form canonical
pairs. With positive scale $\theta$ (`theta`), the coherent-state
overlap is

```math
\langle q\mid k\rangle
=\exp\!\left(-\frac{\|q-k\|^2}{4\theta}
+\frac{\mathrm{i}\,q^\top J k}{2\theta}\right).
```

`J` consists of 2-by-2 blocks `[[0,1],[-1,0]]`; the default is
`theta=sqrt(original_head_dim)`. The implementation retains the overlap's
magnitude and phase. For $\hat{P}_q=|q\rangle\langle q|$,
$\hat{P}_k=|k\rangle\langle k|$, and $\kappa=|\langle q\mid k\rangle|^2$,

```math
\operatorname{Tr}\!\left(
[\hat{P}_q,\hat{P}_k]^\dagger[\hat{P}_q,\hat{P}_k]\right)
=2\kappa(1-\kappa).
```

Finite Gram matrices evaluate these projector expressions without truncating
an oscillator basis. For odd dimension, the monitor uses $L(q)=(q,0)$ and
$L(k)=(k,0)$ and
retains the original `theta`. Dot products and Euclidean distances, hence
overlap magnitudes, are preserved. Consecutive extended coordinates define
`J`. Keep this coordinate pairing fixed across observations, since it defines
the phase used in the projector calculation.

## Query–Key ETOC

For each probe and head, $\hat{P}^{(n)}_{Q,\ell,t}(\mathbf{x})$ and
$\hat{P}^{(n)}_{K,\ell,t}(\mathbf{x})$ average the selected token projectors. With all
$S$ positions, these averages are

```math
\begin{aligned}
\hat{P}^{(n)}_{Q,\ell,t}(\mathbf{x})
&=\frac{1}{S}\sum_{i=1}^{S}\hat{P}_{q^{(n)}_{i,\ell,t}(\mathbf{x})},\\
\hat{P}^{(n)}_{K,\ell,t}(\mathbf{x})
&=\frac{1}{S}\sum_{\mu=1}^{S}\hat{P}_{k^{(n)}_{\mu,\ell,t}(\mathbf{x})}.
\end{aligned}
```

Uppercase subscripts $Q$ and $K$ label token-averaged operators, without a bar.
For the same input $\mathbf{x}$ at steps $t$ and $t-\Delta$, their changes
across the fixed observation interval $\Delta$ (`lag`) are

```math
\begin{aligned}
\hat{V}^{(n)}_{Q,\ell,t}(\mathbf{x})
&=\frac{\hat{P}^{(n)}_{Q,\ell,t}(\mathbf{x})-\hat{P}^{(n)}_{Q,\ell,t-\Delta}(\mathbf{x})}{\Delta},\\
\hat{V}^{(n)}_{K,\ell,t}(\mathbf{x})
&=\frac{\hat{P}^{(n)}_{K,\ell,t}(\mathbf{x})-\hat{P}^{(n)}_{K,\ell,t-\Delta}(\mathbf{x})}{\Delta}.
\end{aligned}
```

Suppressing the fixed input, layer, head, and time indices, the local
normalized commutator is

```math
\frac{\operatorname{Tr}\!\left(
[\hat{V}_Q,\hat{V}_K]^\dagger[\hat{V}_Q,\hat{V}_K]\right)}
{2\operatorname{Tr}(\hat{V}_Q^2)\operatorname{Tr}(\hat{V}_K^2)}.
```

The final signal $\Gamma_\ell^{QK}(t)$ averages local ratios over
$\mathbf{x}\in\mathcal{P}$ and the $H$ heads, with factor $1/(NH)$.
This average runs over complete input sequences; the projector averages above
run over positions within each sequence. The paper uses
all three token positions and `lag=100` training steps. A zero increment has
an undefined ratio; in particular, there is no temporal QK value at step 0.

## Key–Key ETOC

The paper's `token_representatives` setting compares keys at the same training
step. At positions 0 and 1, it selects one representative of each unique input
token. Within each head, every ordered pair of distinct tokens contributes
$C_{\mu,n,\ell,t}^{KK}(\alpha,\alpha')=2\kappa(1-\kappa)$.
Here, $\kappa$ abbreviates $\kappa_{\mu,n,\ell,t}(\alpha,\alpha')$, the squared
coherent overlap of the two selected keys. In this experimental preset,
$\alpha,\alpha'$ identify distinct token inputs at position $\mu$.
The signal $\Gamma_\ell^{KK}(t)$ applies the quantile $Q_p$, with $p=0.9$:
the pooled linear 90th percentile across
positions, heads, and pairs. Repeated occurrences of each token must yield
the same key for this representation.

For general model integration, each key $k^{(n)}_{\mu,\ell,t}(\mathbf{x})$
retains its full input context. The default compares fixed occurrence endpoints
`(probe, token_position)`. It uniformly samples up to 4,096 unordered pairs of
distinct probes at matching positions without replacement, using a fixed
seed. Every pair contributes both directions in each head. Explicit endpoint
pairs can select other comparisons. Probes, positions, pairs, and scale must
remain fixed during training.

Raw $\Gamma_\ell^{KK}(t)$ lies in [0, 0.5]; both nearly identical keys and
negligible coherent overlap can yield small values. The online warning rule tracks changes in this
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

At horizon $T$, each fit uses all finite observations through $T$. It divides
them into two constant-mean segments and minimizes their summed squared
residuals, requiring at least ten measurements on each side. The signal is
rescaled and centered for numerical stability without changing this objective.

Splits tie when errors differ by at most 64 machine epsilons times the total
centered squared magnitude. The earliest tied split wins. Its timestamp is
the first sample in the right segment, denoted $T^{QK}(T;\ell)$ or
$T^{KK}(T;\ell)$; `observed_at` separately records the
available observation horizon.

[Localization](localization.md) compares these fitted times with the Grokking
reference from test accuracy. [Online prediction](online_prediction.md) tracks
the most recent five KK samples and issues a warning when their fitted change
passes the threshold at two consecutive checks.
