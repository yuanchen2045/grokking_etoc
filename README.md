# Grokking ETOC

Grokking ETOC measures changes in one-layer Transformer attention. It locates
Grokking using stable Key–Key and Query–Key ETOC change times, and provides
online warnings from incoming Key–Key measurements.

Keep your task, model, and training loop. Start with one of these three workflows:

1. [Try recorded runs](#try-recorded-runs) to see localization and prediction outputs.
2. [Connect your Transformer](#collect-etocs-from-your-transformer) to measure ETOCs during training.
3. [Export figures](#export-figures) from your recorded measurements.

## Installation

Use Python 3.10 or later. From the repository root, install the library:

```bash
python -m pip install -e .
```

For model capture and PDF export, include PyTorch and plotting:

```bash
python -m pip install -e ".[torch,plots]"
```

## Try Recorded Runs

The package includes saved arithmetic and copy-task measurements. These
examples use the saved data and require no model training.

**Locate Grokking.** Check stable intervals across the sixteen arithmetic runs:

```bash
python -m grokking_etoc.check_stability
```

The command writes a per-seed table and CSV/JSON reports under `artifacts/`.
It asks whether the observed Grokking time lies between the stable KK and QK
change times. Each report keeps the first confirmed interval and the current
active interval. See the [output guide](docs/library_output.md) for an example.

**Try online prediction.** Feed the saved addition KK signal to the predictor:

```bash
python examples/predict_online.py --task addition
```

The result records the first warning's `issued_at` and `expires_at`. At the
recorded cadence, the proposed interval spans the next 2,000 steps. Use
`--task multiplication` or `--task copy` to replay another task. The
[prediction guide](docs/online_prediction.md) explains the rule and evaluation.

## Collect ETOCs from Your Transformer

Choose fixed probe inputs. Implement `extract_qk(model, inputs)` to return
the queries and keys that enter attention, each with shape
`[probe, head, token, head_dim]`. Your model handles its input embedding.

Create one monitor per training run, then call it at a fixed observation
interval. This example records every 100 steps and enables online warnings:

```python
from grokking_etoc import ETOCMonitor, PredictionConfig, capture_qk

monitor = ETOCMonitor(lag=100, prediction_config=PredictionConfig())

# At each observation in your training loop:
q, k = capture_qk(model, probe_inputs, extract_qk)
state = monitor.observe(step, q, k, metrics=evaluate())
if state["prediction"]["new_warning"]:
    print(state["prediction"]["warning"])

monitor.save("artifacts/monitor.json")
```

Your `evaluate()` function returns scalar `train_loss` and `test_loss`, plus
`train_accuracy` and `test_accuracy` when available. Accuracies are fractions
in [0,1]. These metrics supply the plots and evaluation reference; ETOC
measurements determine the change-time estimates and warnings.

To inspect localization, call
`monitor.localize_stable(grokking_time=observed_grokking_time)` with your task's
reference. The result reports `inside`, `outside`, or `unresolved`.

The [model integration guide](docs/model_integration.md) contains a complete
training loop, query/key extraction, and dimension settings. If you already
have KK/QK arrays, use the [signal interface](docs/stable_localization.md#use-the-library).

## Export Figures

Export the monitor's recorded losses and ETOCs into three separate PDFs:

```python
from grokking_etoc import export_figures

paths = export_figures(monitor.to_trace(), "artifacts/figures")
```

| File | Contents |
|---|---|
| `query_key.pdf` | Training/test loss and Query–Key ETOC |
| `key_key.pdf` | Training/test loss and Key–Key ETOC |
| `horizon.pdf` | Both fitted change times as training history grows |

To try the layout with the eight bundled addition runs:

```bash
python examples/export_figures.py --task addition --output artifacts/addition
```

The [figure guide](docs/experiment_workflow.md) covers saved files, multiple
seeds, and Grokking reference settings.

## Method and Results

Localization checks `KK change time < T_g < QK change time` after the two
estimates satisfy the stability rule. Prediction instead issues a future
interval using the recent absolute KK slope. A prediction hit requires
`issued_at < T_g <= expires_at`.

| Evaluation | Result | Details |
|---|---|---|
| Stable localization, original 16 runs | First interval contains `T_g` in 13/16; at least one interval contains it in 15/16 | [Stability rule and results](docs/stable_localization.md) |
| Online prediction, 38 previously inspected runs | 20/28 event hits; 0/10 copy warnings | [Prediction results](docs/online_prediction.md#recorded-results) |
| Online prediction, 6 additional runs | 2/4 event hits; 0/2 copy warnings | [Per-run record](docs/online_prediction_current_results.csv) |

The prediction results use a 2,000-step horizon at a 100-step observation
cadence. The [method guide](docs/method.md) defines the ETOC measurements.

## Advanced Examples and Reproduction

The [example index](docs/examples.md) covers short integration checks,
continuous inputs, and full modular-task training. It also lists the commands
for reproducing the paper's fixed-horizon and stability analyses.

## Limitations

The current framework and experiments focus on **one-layer Transformers**.
The prediction evaluation uses recorded modular-arithmetic and copy tasks;
its [evaluation guide](docs/online_prediction.md#limitations) describes the
scope of those results.

## Development

Run the tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The [benchmark provenance](src/grokking_etoc/data/paper_benchmark_provenance.json)
records the original sixteen traces and checksums.
[CITATION.cff](CITATION.cff) provides the software citation. The public release
needs the final paper citation, complete contributor attribution, and a
software license.
