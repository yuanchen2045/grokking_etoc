# Connect Your Transformer

The model handles its own embedding. Text tokens, image patches, and continuous
sequences use the same interface: return the actual queries and keys that
enter attention scores, including positional transformations.

Each array has shape `[probe, head, token, head_dim]`, where a probe is one fixed
input example. Query and key arrays share these axes. Keep probe order, selected
positions, coordinate order, and head correspondence fixed throughout training.

The workflow is:

1. Choose fixed probe inputs and an observation interval.
2. Capture queries and keys before training and at each observation.
3. Record task metrics alongside the ETOCs at each observation.
4. Read `new_warning` to act when the online predictor first issues a forecast.
5. Call `localize_stable` to compare the current interval with your available
   Grokking reference. Save the history to inspect subsequent changes.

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

Implement `train_step()` with your optimizer update and `extract_qk()` with
your model's query/key interface. Place the fixed probe inputs on the model's
device. Your `evaluate()` function measures the current model in evaluation
mode without gradients and returns scalar `train_loss` and `test_loss`, plus
`train_accuracy` and `test_accuracy` when available. Convert PyTorch values
with `.item()`; accuracies are fractions
in [0,1]. The monitor stores these metrics for plotting; ETOC fits and online
warnings use only the query/key measurements.

For a complete run, use your training budget and observation interval, then
compare the current interval with your independently observed Grokking time:

```python
import json

monitor = track_training(
    model, probe_inputs, train_step, evaluate,
    total_steps=training_budget, every=observation_interval,
)
result = monitor.localize_stable(grokking_time=observed_grokking_time)

with open("artifacts/localization.json", "w", encoding="utf-8") as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
```

Call `localize_stable()` on the returned monitor or after each observation
in your training loop. It accepts the same reference arguments as
[`locate_stable_grokking()`](stable_localization.md#use-the-library).
Configure persistence when creating the monitor through
`ETOCMonitor(stability_config=StabilityConfig(...))`.

## Key Comparisons and Dimensions

For continuous or context-dependent keys, the default measurement compares
fixed pairs from different probes at matching token positions. It samples
at most 4,096 unordered pairs, includes both directions in each head, and
takes the pooled 90th percentile. Select positions through `kk_positions`
or supply explicit endpoint pairs:

```python
monitor = ETOCMonitor(
    lag=100,
    key_pairs=[
        [[0, 0], [1, 0]],
        [[0, 1], [1, 1]],
    ],
)
```

An endpoint is `[probe_index, token_position]`. The default needs two or more
probes; explicit pairs also support within-sequence comparisons.
`max_key_pairs` and `pair_seed` control the default sample.

The paper instead compares one key per unique token at each selected
position. This requires repeated occurrences of a token to yield the same
key. To reproduce those comparisons, use:

```python
monitor = ETOCMonitor(
    probe_tokens,
    kk_mode="token_representatives",
    kk_positions=(0, 1),
    lag=100,
)
```

For any positive head count, the monitor handles an odd `head_dim` by appending
one zero coordinate to the diagnostic inputs while retaining
`theta=sqrt(original_head_dim)`.
For padded inputs, select positions valid in every probe or prepare a fixed
valid selection in the extractor. `query_positions` and `key_positions`
select the Query–Key projector mixtures; all positions enter by default.

## Integration Examples

Run the short arithmetic example to check model capture and measurement:

```bash
python examples/train_demo.py --steps 2 --output artifacts/demo.json
```

This performs two CPU updates and records ETOCs. It is an interface check,
not a run long enough to demonstrate Grokking or issue a forecast. The
complete loop above shows where to enable online prediction in your own code.

For continuous inputs, odd dimensions, or full experiment reproduction, see
the [example index](examples.md). The [prediction guide](online_prediction.md)
explains the warning rule, and the [figure guide](experiment_workflow.md)
exports the recorded losses and ETOCs.
