# Record and Export Experiment Figures

Your code defines the task, Transformer, optimizer and evaluation. The monitor
collects attention measurements during training, and the exporter turns those
records into the paper's three figure layouts.

## Record Measurements

At each observation, pass the current query/key arrays and task metrics:

```python
state = monitor.observe(step, q, k, metrics={
    "train_loss": train_loss,
    "test_loss": test_loss,
    "train_accuracy": train_accuracy,
    "test_accuracy": test_accuracy,
})
monitor.save("artifacts/monitor.json")
```

Compute the metrics at the same training step as the query/key measurement.
Losses come from your task's evaluation code. For regression, omit the accuracy
fields. Each metric accepts a real scalar or `None` for a missing observation.
Convert PyTorch values with `.item()` and express accuracies as fractions in
[0,1]. Metrics do not enter the ETOC fits, stability
tracker or online warning rule.

The [training-loop example](../README.md#collect-etocs-from-your-transformer)
shows how to capture query/key arrays with shape `[probe, head, token, head_dim]`.
Keep probe identities and their order fixed across observations. Head count
and dimension come from the model's arrays, so they need no second configuration
in the library.

## Export One Run or Several Seeds

```python
from grokking_etoc import export_figures, load_trace

# During the same Python session:
paths = export_figures(monitor.to_trace(), "artifacts/figures")

# Or reopen the saved measurements:
trace = load_trace("artifacts/monitor.json")
paths = export_figures(trace, "artifacts/figures")
```

The exporter writes three separate vector PDFs:

| File | Layout |
|---|---|
| `query_key.pdf` | Training/test loss above Query-Key ETOC. |
| `key_key.pdf` | Training/test loss above Key-Key ETOC. |
| `horizon.pdf` | Query-Key and Key-Key change times versus the available training steps. |

For several seeds, pass a mapping from panel titles to traces:

```python
runs = {
    "Seed 0": load_trace("runs/seed0/metrics.csv"),
    "Seed 1": load_trace("runs/seed1/metrics.csv"),
}
paths = export_figures(runs, "artifacts/figures", png=True)
```

Runs retain their own observations and axes; the exporter neither averages
seeds nor interpolates their measurements. Each figure has one shared legend
above its panels. `png=True` also saves previews, while the returned mapping
contains the three PDF paths. Reusing an output directory replaces the named
figures there.

## Change Times and the Grokking Reference

The ETOC figures mark the final available two-mean change-time estimate for
their signal. The Horizon figure recomputes that estimate for every available
prefix. An estimate appears after the fit has enough observations; invalid
fits leave gaps. `min_segment=10` requires ten finite signal observations on
each side of the split. Match it to the monitor if you change that setting.

By default, three consecutive test accuracies at or above 90% define the
Grokking reference. Their spacing is `accuracy_cadence=100` training steps.
The line appears only after all three observations confirm it; its location
is the first observation in that sequence. For another measurement schedule:

```python
paths = export_figures(trace, "artifacts/figures", accuracy_cadence=50)
```

For a task with another definition of Grokking, provide its observed time:

```python
paths = export_figures(trace, "artifacts/figures", grokking_times=6500)
paths = export_figures(runs, "artifacts/figures",
                       grokking_times={"Seed 0": 3200, "Seed 1": 4500})
```

For regression or other traces without test accuracy, the plots contain no
Grokking reference unless you supply one. Accuracy and supplied reference
times do not affect either fitted change-time curve. The Horizon curves show
the history of the estimates; use `localize_stable` for stable-interval
confirmation and the online predictor's report for warning issuance.

## Use Existing Arrays or Files

An in-memory trace is a dictionary of aligned one-dimensional arrays:

```python
trace = {
    "step": steps,
    "kk": kk_signal,
    "qk": qk_signal,
    "train_loss": train_losses,
    "test_loss": test_losses,
    "test_accuracy": test_accuracies,  # Optional; fractions in [0,1].
}
paths = export_figures(trace, "artifacts/figures")
```

Steps must be strictly increasing nonnegative integers. Missing observations
use `None` or `NaN`; curves retain their gaps. `train_ce` and `test_ce` are
accepted aliases for the loss fields used by the paper examples. With
`loss_scale="auto"`, positive losses use a logarithmic axis; zero or negative
losses use a linear axis. Explicit `loss_scale="log"` requires positive losses.

`load_trace` accepts NPZ files with these arrays, CSV files with these columns,
and monitor JSON files containing a `records` list. An older monitor file that
contains only ETOCs needs its separately recorded losses; the original modular
example's `metrics.csv` already includes them.

From the repository root, export saved files with:

```bash
python examples/export_figures.py runs/seed0/metrics.csv runs/seed1/metrics.csv --labels "Seed 0" "Seed 1" --output artifacts/figures
```

To inspect the bundled measurements without training:

```bash
python examples/export_figures.py --task addition --output artifacts/addition
python examples/export_figures.py --task multiplication --output artifacts/multiplication
python examples/export_figures.py --task copy --output artifacts/copy
```

The arithmetic examples contain eight seeds each; the bundled copy example
contains Seed 6. The existing training examples retain their fixed architectures
and save their measurements for the same exporter.
