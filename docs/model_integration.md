# Connect Your Model and Export Figures

Keep your model's embedding, task, and training loop. Return the actual
queries and keys entering one attention layer, including positional
transformations, as arrays shaped `[probe, head, token, head_dim]`. Keep probe
identities/order, token positions, coordinates, and head correspondence fixed.

These axes correspond to $[N,H,S,d_h]$: $N$ probe inputs $\mathbf{X}\in\mathcal{P}$,
$H$ heads, $S$ token positions, and head dimension $d_h$.
Each $x_i\in\mathbb{R}^{d_{\mathrm{in}}}$ is one input token vector;
$\mathbf{X}\in\mathbb{R}^{S\times d_{\mathrm{in}}}$ stacks the $S$ vectors as rows.
The model's embedding map
$\operatorname{Embed}_t:\mathbb{R}^{d_{\mathrm{in}}}\to\mathbb{R}^{d_{\mathrm{model}}}$
constructs the initial hidden states. With the paper's positional embeddings,

```math
\begin{aligned}
h_{i,0,t}(\mathbf{X})
&=\operatorname{Embed}_t(x_i)+E_{\mathrm{pos};t}[i],\\
H_{0,t}(\mathbf{X})
&=[h_{1,0,t}(\mathbf{X})^\top;\ldots;h_{S,0,t}(\mathbf{X})^\top]
\in\mathbb{R}^{S\times d_{\mathrm{model}}}.
\end{aligned}
```

`capture_qk` passes `inputs` unchanged to your extractor, so use the input
format your model expects. A batch of vector sequences has shape
`[N,S,d_in]`; the paper's discrete-task model accepts token IDs with shape
`[N,S]` and performs its own embedding lookup. The
[experiment guide](paper_experiments.md#shared-settings) connects that lookup
to the vector notation.

## Collect Measurements

```python
from grokking_etoc import ETOCMonitor, PredictionConfig, capture_qk


def extract_qk(model, inputs):
    # Adapt this call to your model's query/key interface.
    predictions, q, k = model(inputs, return_qk=True)
    return q, k


def track_training(model, probe_inputs, train_step, evaluate, total_steps, every=100):
    monitor = ETOCMonitor(lag=every, prediction_config=PredictionConfig())

    def observe(step):
        q, k = capture_qk(model, probe_inputs, extract_qk)
        state = monitor.observe(step, q, k, metrics=evaluate())
        if state["prediction"]["new_warning"]:
            print(state["prediction"]["warning"])

    observe(0)
    for step in range(1, total_steps + 1):
        model.train()
        train_step()
        if step % every == 0:
            observe(step)

    monitor.save("artifacts/monitor.json")
    return monitor
```

`train_step()` performs your optimizer update. Put probes on the model's
device. `capture_qk` runs capture in evaluation mode without gradients and
restores the model's previous training modes. `evaluate()` should likewise
measure in evaluation mode without gradients. It returns scalar `train_loss`
and `test_loss`, optionally `train_accuracy` and `test_accuracy` in [0,1].
Convert tensor scalars with `.item()`; use `None` for missing values.

Loss metrics supply plot curves, and test accuracy provides the Grokking
reference. The monitor computes ETOCs from the captured queries and keys and
checks the KK signal for online warnings. Temporal QK compares captures one
lag apart; its first comparison uses captures at steps 0 and `lag`.

## Key Pairs and Dimensions

The default KK measurement compares fixed endpoints from different probes
at matching token positions. It samples at most 4,096 unordered pairs,
includes both directions in each head, and takes the pooled 90th percentile.
`kk_positions`, `max_key_pairs`, and `pair_seed` control this fixed selection.
The default requires at least two probes. Explicit pairs can instead include
within-sequence comparisons; an endpoint is `[probe_index, token_position]`:

```python
monitor = ETOCMonitor(
    lag=100,
    key_pairs=[[[0, 0], [1, 0]], [[0, 1], [1, 1]]],
)
```

The paper uses one key per unique token at each operand position. Repeated
occurrences of a token must yield the same key for this setting:

```python
monitor = ETOCMonitor(
    probe_tokens, kk_mode="token_representatives",
    kk_positions=(0, 1), lag=100,
    prediction_config=PredictionConfig(),
)
```

For any positive head count, an odd `head_dim` is supported by appending one
zero coordinate to the diagnostic vectors while retaining
`theta=sqrt(original_head_dim)`. For padded inputs, select positions valid in
every probe or prepare a fixed valid selection in the extractor.
`query_positions` and `key_positions` select the QK projector mixtures; all
positions enter by default. The [method guide](method.md) defines each choice.

## Localize and Save

```python
result = monitor.localize(grokking_time=observed_grokking_time)
stable = monitor.localize_stable(grokking_time=observed_grokking_time)
```

The first method applies the paper's full-history fits at the selected
horizon. The second reads the optional stable-interval tracker. Both return
`inside`, `outside`, or `unresolved` membership relative to the supplied
reference. See [localization](localization.md) for reference availability,
accuracy-derived references, and existing-array interfaces.

## Export Figures

```python
from grokking_etoc import export_figures, load_trace

paths = export_figures(monitor.to_trace(), "artifacts/figures")
trace = load_trace("artifacts/monitor.json")
paths = export_figures(trace, "artifacts/saved_figures", png=True)
```

| File | Contents |
|---|---|
| `query_key.pdf` | Training/test loss above Query–Key ETOC. |
| `key_key.pdf` | Training/test loss above Key–Key ETOC. |
| `horizon.pdf` | Both fitted change times across increasing history prefixes. |

By default, `export_figures` uses the complete supplied trace range for all
panels. `curve_horizon=10000` restricts the loss/ETOC panels and their fitted
change markers to 10,000 steps while retaining all available prefixes in
`horizon.pdf`:

```python
paths = export_figures(trace, "artifacts/paper_layout", curve_horizon=10000)
```

Pass a mapping such as `{"Seed 0": trace0, "Seed 1": trace1}` for multiple
panels. Each seed gets its own panels with its recorded measurements.
`png=True` adds previews. Reusing an output directory replaces
the three named files. The return mapping contains PDF paths.

The default reference is the first of three consecutive test accuracies at
least 90%, with `accuracy_cadence=100`. Change the cadence to match your data.
A scalar `grokking_times=observed_time` supplies a single trace's reference;
a group accepts a label-to-time mapping. Use this argument to mark Grokking
when the trace lacks test accuracy.

`load_trace` accepts aligned NPZ/CSV fields or monitor JSON with `records`.
An in-memory trace needs `step`, `kk`, `qk`, `train_loss`, and `test_loss`;
`train_ce`/`test_ce` are accepted aliases. Accuracy is optional. Steps are
strictly increasing nonnegative integers; `None`/`NaN` leaves gaps.
`loss_scale="auto"` uses log axes only for positive finite losses.

```bash
python examples/export_figures.py artifacts/monitor.json --output artifacts/figures
python examples/export_figures.py --task addition --output artifacts/addition
```

The task option loads all eight localization seeds and defaults to the
paper's 10,000-step loss/ETOC panels and 20,000-step horizon refits;
`multiplication` and `copy` work the same way. Custom files retain their
complete range unless `--curve-horizon` is supplied. See the
[manifest](paper_experiments.md) for training and saved-data reproduction.
