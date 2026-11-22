# Grokking ETOC

Grokking ETOC measures changes in Transformer query and key vectors. It
reproduces the paper's change-time localization and online KK warning analyses,
and lets you collect the same observables from your own model.

## Install

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -e ".[torch,plots]"
```

Use `python -m pip install -e .` for scalar replay without model capture or plots.

## Reproduce the Paper

The package contains **44 distinct modulo-113 runs**, collected for 20,000
steps with measurements every 100 steps. Saved measurements require no training.

| Cohort | Addition seeds | Multiplication seeds | Copy seeds | Runs |
|---|---|---|---|---:|
| Localization and horizon figures | 0–7 | 0–7 | 0–7 | 24 |
| Online prediction, Table 1 | 12–19 | 12–19 | 12–15 | 20 |

Check the localization result and reproduce the online prediction table:

```bash
python -m grokking_etoc.check_paper --horizon 10000
python -m grokking_etoc.check_prediction --output artifacts/prediction
```

The first command checks the strict KK–Grokking–QK bracket in **15/16**
arithmetic runs at 10,000 steps. Table 1's frozen KK rule warns successfully in
**13/16** new arithmetic runs within 2,000 steps before Grokking; copy controls
produce **0/4** warnings. The prediction command saves per-run and summary
CSV/JSON files. See the [experiment manifest](docs/paper_experiments.md) for
settings, task-level results, provenance, and documented draft discrepancies.

Export all eight seeds of a task, or replay one online prediction run:

```bash
python examples/export_figures.py --task addition --output artifacts/addition
python examples/export_figures.py --task multiplication --output artifacts/multiplication
python examples/export_figures.py --task copy --output artifacts/copy
python examples/predict_online.py --task addition --seed 12
```

The exporter writes `query_key.pdf` and `key_key.pdf` through step 10,000,
and `horizon.pdf` with refits through 20,000. The prediction example defaults
to seed 12; arithmetic seeds 12–19 and copy seeds 12–15 are available. Its
first warning uses the observed KK history, with no QK input or timing regressor.

## Connect Your Model

Choose fixed probe inputs. Implement `extract_qk(model, inputs)` to return
queries and keys entering attention, each shaped `[probe, head, token, head_dim]`.
Your model supplies its own embedding and training loop.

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
`train_accuracy` and `test_accuracy` fractions in [0,1]. Metrics provide plot
curves and an evaluation reference; they do not trigger warnings. The
[model integration guide](docs/model_integration.md) covers a complete loop,
the paper's token-representative KK setting, and saved-file export.

For scalar arrays, use [localization](docs/localization.md) or the
[online predictor](docs/online_prediction.md). The [method guide](docs/method.md)
defines the observables and numerical checks.

## Training and Development

[Paper training commands](docs/paper_experiments.md#training-from-scratch) use
`examples/train_modular.py` and the supplied one-layer architecture. Training
is separate from the saved-data commands above.

```bash
python -m unittest discover -s tests -v
```

See [CITATION.cff](CITATION.cff) for the software citation.
