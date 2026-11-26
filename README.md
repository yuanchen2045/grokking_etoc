# Grokking ETOC

Grokking ETOC tracks Transformer query and key geometry to locate Grokking and
issue online warnings. Use it to monitor your own model, reproduce the paper's
results, and export loss, ETOC, and change-time figures.

## Install

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -e ".[torch,plots]"
```

Use `python -m pip install -e .` for scalar replay without model capture or plots.

## Reproduce the Paper

The package contains **44 distinct modulo-113 runs**, collected for 20,000
steps with measurements every 100 steps. The commands below analyze these
saved measurements.

| Cohort | Addition seeds | Multiplication seeds | Copy seeds | Runs |
|---|---|---|---|---:|
| Localization and horizon figures | 0–7 | 0–7 | 0–7 | 24 |
| Online prediction, Table 1 | 12–19 | 12–19 | 12–15 | 20 |

Check the localization result and reproduce the online prediction table:

```bash
python -m grokking_etoc.check_paper --horizon 10000
python -m grokking_etoc.check_prediction --output artifacts/prediction
```

The first command checks whether Grokking falls between the KK and QK change
times. At 10,000 steps, this ordering holds in **15/16** arithmetic runs.
The second command reproduces Table 1: the KK warning rule succeeds in
**13/16** new arithmetic runs within 2,000 steps before Grokking, with **0/4**
warnings on copy controls. It saves per-run and summary CSV/JSON files.
The [experiment guide](docs/paper_experiments.md) lists the settings and
task-level results.

Export all eight seeds of a task, or replay one online prediction run:

```bash
python examples/export_figures.py --task addition --output artifacts/addition
python examples/export_figures.py --task multiplication --output artifacts/multiplication
python examples/export_figures.py --task copy --output artifacts/copy
python examples/predict_online.py --task addition --seed 12
```

The exporter writes `query_key.pdf` and `key_key.pdf` through step 10,000,
and `horizon.pdf` with refits through 20,000. The prediction example replays
addition seed 12 and reports its first warning from the incoming KK signal.

## Connect Your Model

Keep your model's embedding and training loop. Choose fixed probe inputs and
implement `extract_qk(model, inputs)` to return the queries and keys entering
attention, each shaped `[probe, head, token, head_dim]`, or $[N,H,S,d_h]$
in the paper's notation. Collect them at regular
training steps; the monitor computes ETOCs, checks for warnings, and saves the
measurements for localization and figure export.

```python
from grokking_etoc import ETOCMonitor, PredictionConfig, capture_qk, export_figures

monitor = ETOCMonitor(lag=100, prediction_config=PredictionConfig())

# Observe before training (step 0), then every 100 optimizer steps:
q, k = capture_qk(model, probe_inputs, extract_qk)
state = monitor.observe(step, q, k, metrics=evaluate())
if state["prediction"]["new_warning"]:
    print(state["prediction"]["warning"])

monitor.save("artifacts/monitor.json")
paths = export_figures(monitor.to_trace(), "artifacts/figures")
```

`evaluate()` returns scalar `train_loss` and `test_loss`, with optional
`train_accuracy` and `test_accuracy` fractions in [0,1]. Losses provide the plot
curves, test accuracy supplies the Grokking reference, and the KK signal drives
online warnings. The [model integration guide](docs/model_integration.md)
covers a complete loop,
the paper's token-representative KK setting, and saved-file export.

For scalar arrays, use [localization](docs/localization.md) or the
[online predictor](docs/online_prediction.md). The [method guide](docs/method.md)
defines the observables and numerical checks.

## Limitations

The experiments evaluate one-layer Transformers. Validation on deeper
architectures remains future work.

## Training and Development

[Paper training commands](docs/paper_experiments.md#training-from-scratch) use
`examples/train_modular.py` and the supplied one-layer architecture. Training
is separate from the saved-data commands above.

```bash
python -m unittest discover -s tests -v
```

See [CITATION.cff](CITATION.cff) for the software citation.
