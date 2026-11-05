"""Live-training ETOC integration with the paper's arithmetic model.

Install the project and its Torch example dependency, then run from the root::

    python examples/train_demo.py
    python examples/train_demo.py --task multiplication --steps 2 --device cpu
    python examples/train_demo.py --task copy --steps 2 --output demo-report.json

The default performs two full-batch CPU updates. It preserves the source
architecture, initialization, task-specific split/probes, and AdamW settings.
The short schedule and per-update observation make the integration quick to
check. Change-time fitting starts after twenty finite observations. Use an
explicit --steps value for a longer run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .demo_model import DemoConfig, OneLayerTransformer, build_data, fixed_probe_tokens
else:
    from demo_model import DemoConfig, OneLayerTransformer, build_data, fixed_probe_tokens


def _nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("steps must be nonnegative")
    return value


def observe_probe(monitor, model, probe_tensor, step):
    """Read fixed-input q/k under eval/no_grad, restoring the training flag."""
    from grokking_etoc import capture_qk

    q_array, k_array = capture_qk(model, probe_tensor, lambda net, inputs: net(inputs)[1:])
    monitor.observe(step, q_array, k_array)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=_nonnegative_int, default=2)
    parser.add_argument("--task", choices=("addition", "multiplication", "copy"), default="addition")
    parser.add_argument("--device", default="cpu", help="Torch device; default: cpu")
    parser.add_argument("--output", type=Path, help="Optional monitor JSON report path")
    args = parser.parse_args(argv)

    # Lazy import keeps model-only checks independent of monitor installation.
    from grokking_etoc import ETOCMonitor

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(0)
    cfg = DemoConfig(task=args.task)
    data = build_data(cfg)
    # The monitor receives the immutable NumPy input identity before any readout.
    probe_tokens = fixed_probe_tokens(cfg, data)
    probe_tokens.setflags(write=False)
    monitor = ETOCMonitor(probe_tokens, lag=1, min_segment=10)
    model = OneLayerTransformer(cfg).to(device)
    train_tokens = torch.tensor(data["train_tokens"], dtype=torch.long, device=device)
    train_targets = torch.tensor(data["train_targets"], dtype=torch.long, device=device)
    probe_tensor = torch.tensor(probe_tokens, dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "weight_decay": 1.0}],
        lr=1e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=1.0,
        foreach=False, fused=False,
    )

    observe_probe(monitor, model, probe_tensor, step=0)
    losses = []
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=False):
            logits, _, _ = model(train_tokens)
            loss = F.cross_entropy(logits.to(torch.float64), train_targets)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
            raise FloatingPointError("Nonfinite training gradient")
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        observe_probe(monitor, model, probe_tensor, step=step)

    report = monitor.report()
    if args.output is not None:
        monitor.save(args.output)
    result = {
        "scope": "Short training-loop integration with the paper's model and token-pair preset.",
        "task": args.task,
        "device": str(device),
        "optimizer_updates": args.steps,
        "probe_examples": len(probe_tokens),
        "qk_shape": [len(probe_tokens), cfg.n_heads, cfg.sequence_length, cfg.d_head],
        "pre_update_train_cross_entropy": losses,
        "monitor": report,
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
