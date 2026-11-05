"""Monitor a one-layer Transformer on continuous-input sequence regression.

Run: python examples/train_continuous.py --steps 2 --output artifacts/continuous.json
The model owns the input embedding. Three heads of dimension five demonstrate
odd head counts and automatic zero-padding in the diagnostic representation.
"""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from grokking_etoc import ETOCMonitor, capture_qk


class ContinuousTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(4, 15)
        self.position = nn.Parameter(torch.zeros(4, 15))
        self.qkv = nn.Linear(15, 45)
        self.output = nn.Linear(15, 15)
        self.ffn = nn.Sequential(nn.Linear(15, 30), nn.GELU(), nn.Linear(30, 15))
        self.readout = nn.Linear(15, 1)

    def forward(self, inputs, return_qk=False):
        h = self.embedding(inputs) + self.position
        q, k, v = [x.reshape(len(h), 4, 3, 5).transpose(1, 2)
                   for x in self.qkv(h).chunk(3, dim=-1)]
        weights = torch.softmax(q @ k.transpose(-1, -2) / (5 ** .5), dim=-1)
        attention = (weights @ v).transpose(1, 2).reshape(len(h), 4, 15)
        h = h + self.output(attention)
        h = h + self.ffn(h)
        prediction = self.readout(h.mean(dim=1)).squeeze(-1)
        return (prediction, q, k) if return_qk else prediction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('artifacts/continuous.json'))
    args = parser.parse_args(argv)
    if args.steps < 0:
        parser.error('--steps must be nonnegative')
    torch.set_num_threads(2)
    torch.manual_seed(19)
    inputs = torch.randn(16, 4, 4)
    targets = inputs[:, :, 0].sum(dim=1)
    probes = inputs[:4].clone()
    model = ContinuousTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    monitor = ETOCMonitor(lag=1, max_key_pairs=24)

    def observe(step):
        q, k = capture_qk(model, probes, lambda net, x: net(x, return_qk=True)[1:])
        return monitor.observe(step, q, k)

    observe(0)
    losses = []
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(inputs) - targets) ** 2)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        observe(step)
    monitor.save(args.output)
    result = {'task': 'continuous_sequence_regression', 'optimizer_steps': args.steps,
              'training_mse': losses, 'report': monitor.report()}
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == '__main__':
    main()
