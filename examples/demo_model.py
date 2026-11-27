"""Small standalone model/data adapter for the live ETOC integration demo.

The model matches ``output/task-coherent-otoc-20261002/engine.py`` and the
softmax branch of ``Grokking_QK_CrossTime_EqualTime_3Seeds_10k.ipynb``: one
pre-LN block, four 32-dimensional heads, and a 512-wide ReLU MLP. It returns
the actual pre-attention q/k coordinates for all three tokens, not weights.

Addition preserves the notebook's Python-random split and probe permutations.
Multiplication preserves the engine's NumPy-random split and probe permutations.
Copy uses the addition input domain/split/probes and changes the target to the
first operand. This copy convention is an explicit demo choice. No research
runtime, transformation controls, or archived checkpoints are required.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DemoConfig:
    """Fixed architecture with the original data/probe seeds and 30% split.

    Paper notation: sequence_length=S, n_heads=H, d_head=d_h,
    d_model=d_model, and probe_examples=N.
    """

    task: str = "addition"
    data_seed: int = 0
    probe_seed: int = 2026
    probe_examples: int = 64
    p: int = 113

    train_fraction = 0.3
    d_model = 128
    n_heads = 4
    d_head = 32
    d_mlp = 512
    sequence_length = 3

    @property
    def vocab_size(self):
        return self.p + 1

    @property
    def num_classes(self):
        return self.p - 1 if self.task == "multiplication" else self.p

    def validate(self):
        if self.task not in ("addition", "multiplication", "copy"):
            raise ValueError("task must be addition, multiplication, or copy")
        if (isinstance(self.p, bool) or not isinstance(self.p, int) or self.p < 3
                or any(self.p % divisor == 0 for divisor in range(2, math.isqrt(self.p) + 1))):
            raise ValueError("p must be a prime integer >= 3")
        for name in ("data_seed", "probe_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
                raise ValueError(f"{name} must be an integer in [0, 2**32)")
        if isinstance(self.probe_examples, bool) or not isinstance(self.probe_examples, int) or self.probe_examples < 2:
            raise ValueError("probe_examples must be an integer >= 2")
        return self


class OneLayerTransformer(nn.Module):
    """Unmasked stable softmax attention, with two pre-LN residual blocks.

    Forward returns ``(logits, q, k)``; q/k have shape ``[batch,4,3,32]``.
    For the fixed probes this is [N,H,S,d_h]. Each input sequence is bold x
    in the paper; its token vectors x_i are one-hot representations of IDs.
    Learned token-ID lookup plus positional lookup constructs H_{0,t}(bold x)
    with shape [S,d_model]; logits contain the class scores z_c(bold x).
    All parameters use float32, Gaussian fan-in initialization, zero biases,
    and LayerNorm gamma/beta of one/zero. There is no final LayerNorm.
    """

    def __init__(self, cfg: DemoConfig):
        super().__init__()
        self.cfg = cfg.validate()
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.sequence_length, cfg.d_model)
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.W_Q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_K = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_V = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_O = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=1e-5)
        self.W_1 = nn.Linear(cfg.d_model, cfg.d_mlp, bias=True)
        self.W_2 = nn.Linear(cfg.d_mlp, cfg.d_model, bias=True)
        self.activation = nn.ReLU()
        self.unembed = nn.Linear(cfg.d_model, cfg.num_classes, bias=False)
        self.to(dtype=torch.float32)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=1.0 / math.sqrt(module.in_features))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=1.0 / math.sqrt(self.cfg.d_model))
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        cfg = self.cfg
        if tokens.ndim != 2 or tokens.shape[1] != cfg.sequence_length or tokens.dtype != torch.long:
            raise ValueError("tokens must be torch.long [batch,3]")
        batch, length = tokens.shape
        h = self.token_embedding(tokens) + self.position_embedding(torch.arange(length, device=tokens.device))[None]
        normalized = self.ln1(h)
        q = self.W_Q(normalized).reshape(batch, length, cfg.n_heads, cfg.d_head).transpose(1, 2)
        k = self.W_K(normalized).reshape(batch, length, cfg.n_heads, cfg.d_head).transpose(1, 2)
        v = self.W_V(normalized).reshape(batch, length, cfg.n_heads, cfg.d_head).transpose(1, 2)
        attention = F.log_softmax((q / math.sqrt(cfg.d_head)) @ k.transpose(-2, -1), dim=-1).exp()
        a = self.W_O((attention @ v).transpose(1, 2).reshape(batch, length, cfg.d_model))
        r = h + a
        output_h = r + self.W_2(self.activation(self.W_1(self.ln2(r))))
        logits = self.unembed(output_h[:, -1])
        return logits, q, k


def build_data(cfg: DemoConfig):
    """Build the full task domain on CPU as NumPy int64 arrays.

    Addition/copy use operands 0..p-1; multiplication uses 1..p-1 and target
    ``(a*b) % p - 1``. Every input uses token IDs ``[a,b,p]``. The returned split
    matches its task's source ordering; no labels participate in the split.
    """
    cfg.validate()
    lower = 1 if cfg.task == "multiplication" else 0
    pairs = [(a, b) for a in range(lower, cfg.p) for b in range(lower, cfg.p)]
    if cfg.task != "multiplication":
        random.Random(cfg.data_seed).shuffle(pairs)
    operands = np.asarray(pairs, dtype=np.int64)
    tokens = np.column_stack((operands, np.full(len(pairs), cfg.p, dtype=np.int64)))
    if cfg.task == "multiplication":
        targets = (operands[:, 0] * operands[:, 1]) % cfg.p - 1
        order = np.random.default_rng(cfg.data_seed).permutation(len(tokens))
    else:
        targets = ((operands[:, 0] + operands[:, 1]) % cfg.p
                   if cfg.task == "addition" else operands[:, 0].copy())
        order = np.arange(len(tokens), dtype=np.int64)
    cut = int(cfg.train_fraction * len(tokens))
    train_indices, test_indices = order[:cut], order[cut:]
    return {
        "tokens": tokens,
        "targets": targets,
        "train_tokens": tokens[train_indices].copy(),
        "train_targets": targets[train_indices].copy(),
        "test_tokens": tokens[test_indices].copy(),
        "test_targets": targets[test_indices].copy(),
    }


def fixed_probe_tokens(cfg: DemoConfig, data=None):
    """Return a fixed, label-independent held-out input permutation as NumPy.

    The returned [N,S] integer array encodes the fixed full probe sequences.
    Default settings retain the original 64 probes. The three token positions
    are all kept; changing probe membership during training is unsupported.
    """
    cfg.validate()
    data = build_data(cfg) if data is None else data
    ntest = len(data["test_tokens"])
    if cfg.probe_examples > ntest:
        raise ValueError("Insufficient held-out inputs for the fixed probe")
    if cfg.task == "multiplication":
        indices = np.random.default_rng(cfg.probe_seed).permutation(ntest)
    else:
        indices = list(range(ntest))
        random.Random(cfg.probe_seed).shuffle(indices)
    tokens = data["test_tokens"][indices[:cfg.probe_examples]].copy()
    if any(len(np.unique(tokens[:, axis])) < 2 for axis in (0, 1)):
        raise ValueError("The fixed probe must contain variation in both operands")
    return tokens
