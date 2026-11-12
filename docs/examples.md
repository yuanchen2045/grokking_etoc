# Examples and Reproduction

Start with the three workflows in the [README](../README.md): try recorded
runs, connect your Transformer, or export figures. This page collects the
additional examples and experiment commands. Run commands from the repository
root after installation.

## Everyday Use

| Goal | Entry Point | Output |
|---|---|---|
| Check stable localization on saved runs | `python -m grokking_etoc.check_stability` | Per-seed interval reports and CSV/JSON |
| Replay online warnings | [predict_online.py](../examples/predict_online.py) | First warning, forecast interval, and signal history |
| Export paper-style figures | [export_figures.py](../examples/export_figures.py) | Separate Loss–QK, Loss–KK, and Horizon PDFs |
| Connect an existing model | [Model integration guide](model_integration.md) | ETOCs, task metrics, and online warnings from your loop |

## Short Integration Check

[train_demo.py](../examples/train_demo.py) uses the paper's arithmetic model
to show how a training loop supplies queries and keys to the monitor:

```bash
python examples/train_demo.py --steps 2 --output artifacts/demo.json
```

The default runs two CPU optimizer updates and records ETOCs. It checks the
integration and produces a monitor report; two updates are insufficient to
demonstrate Grokking. The [complete integration loop](model_integration.md)
shows how to enable the online predictor as well.

## Continuous Inputs and Odd Dimensions

[train_continuous.py](../examples/train_continuous.py) uses sequence regression
with a learned embedding, three attention heads, and five dimensions per head:

```bash
python examples/train_continuous.py --steps 2 --output artifacts/continuous.json
```

This short CPU example demonstrates input handling and measurement. The
diagnostic representation adds a zero coordinate to each odd-dimensional
head; the Transformer keeps its original dimensions. See
[key comparisons and dimensions](model_integration.md#key-comparisons-and-dimensions)
for custom probe pairs and position selection.

## Train Modular Experiments

[train_modular.py](../examples/train_modular.py) runs full experiments and saves
losses, accuracies, q/k histories, ETOCs, checkpoints, and localization reports:

```bash
python examples/train_modular.py
```

Its default trains modulo97 addition and multiplication with seeds 0 and 1,
for 20,000 steps each on CUDA. Add `--device cpu` to use the CPU. It compares
stability windows 10, 20, and 30 and writes results under `artifacts/modular`.
The [moduli report](moduli_transfer.md) describes the recorded experiments.

[demo_model.py](../examples/demo_model.py) defines the shared arithmetic
Transformer and data construction used by the training scripts. It is a
support module, not an additional command to run.

## Reproduce Localization Analyses

To compare the current stability rule with a longer confirmation window:

```bash
python -m grokking_etoc.check_stability
python -m grokking_etoc.check_stability --window 30
```

For the paper's original fixed-horizon comparisons:

```bash
python -m grokking_etoc.check_paper --horizon 10000
python -m grokking_etoc.check_paper --horizon 20000
```

[replay_trace.py](../examples/replay_trace.py) inspects one saved seed-6 run
using the original localization fit and an optional plot:

```bash
python examples/replay_trace.py --task addition --until 10000 --plot
```

These commands read saved measurements. The [stability guide](stable_localization.md)
defines interval confirmation; the [original localization guide](localization.md)
defines the fixed-horizon analysis.
