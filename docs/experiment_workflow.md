# Experiment Configuration and Figures

The library measures ETOCs from a supplied Transformer and returns change-time
estimates, stable intervals and optional online warnings. Its training examples
also save the measurements needed for further analysis. The current plotting
helper produces a single-run overview; the paper's multi-seed Loss, ETOC and
Horizon layouts are not yet available through a combined export command.

## Use Your Own Task and Transformer

Your code defines the task, model, optimizer and evaluation procedure. Choose
the head count and dimension when constructing the model, then provide its
actual query/key arrays through `capture_qk`. The arrays have shape
`[probe, head, token, head_dim]`.

The monitor reads the head axes from those arrays. Odd head counts are valid;
when `head_dim` is odd, it appends a zero coordinate to the diagnostic inputs.
The [capture example](../README.md#collect-etocs-from-your-transformer) shows
where to call the monitor during training. Run that training loop with a new
model and monitor for each seed.

Record train/test losses and accuracies in your evaluation procedure. ETOCs
depend on queries and keys, while losses also depend on predictions, targets
and the task's loss function. Supplying query/key arrays alone therefore
does not supply a loss curve.

## Run the Included Modular Example

```bash
python examples/train_modular.py --modulus 97 --tasks addition multiplication --seeds 0 1 --steps 20000 --every 100
```

`--seeds 0 1` selects two model initializations. `--steps` sets the optimizer
budget, and `--every` sets the measurement interval. The example supports
addition, multiplication and copy tasks with the paper's fixed architecture:
four heads, 32 dimensions per head and model dimension 128. It does not expose
head count or head dimension as command-line arguments.

Each run has its own directory under `artifacts/modular/`:

| File | Contents |
|---|---|
| `config.json` | Task, model, optimizer, seed and sampling settings. |
| `metrics.csv` | Steps, train/test loss, accuracy, QK ETOC and KK ETOC. |
| `qk_history.npz` | Actual query/key arrays at each observation. |
| `monitor.json` | Scalar ETOC history, latest fits and stable episodes. |
| `localization.json` | Per-seed interval results for stability windows 10, 20 and 30. |
| `summary.json` | Reference times, first/current intervals, episode counts and run provenance. |

These outputs retain individual runs and their measurements. A count of
successful seeds is one summary derived from those per-seed results.

## Current Figure Support

```bash
python examples/replay_trace.py --task addition --until 10000 --plot
```

This exports one bundled seed-6 trajectory as a PDF with three panels:
train/test accuracy, Query–Key ETOC and Key–Key ETOC. It marks the estimated
change times and the supplied accuracy reference. The helper
`grokking_etoc.plotting.plot_trace` also accepts arrays with the same schema.

The paper's figure set needs three additional pieces of integration:

1. A shared run interface that accepts custom model/task factories and seed settings.
2. Recording of loss, accuracy, ETOC and change-time history in a common format.
3. PDF exporters for Loss–QK, Loss–KK and Horizon layouts across multiple seeds.

A Horizon figure follows the two fitted change times as the available training
prefix grows. A fit at the final step gives only one pair of times; plotting
the Horizon curve requires fits at successive prefixes. This history is
separate from the stable-interval summary and the online forecast interval.
