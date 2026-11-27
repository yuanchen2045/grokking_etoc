"""Explicit adapters for user models; no assumptions about module names."""
from contextlib import contextmanager
import numpy as np


@contextmanager
def _evaluation(model):
    import torch
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def capture_qk(model, inputs, extractor):
    """Call extractor(model, inputs)->(q,k), preserving per-module train modes.

    The extractor returns the actual attention queries/keys, after positional
    transforms if any, with [probe,head,token,head_dim] = [N,H,S,d_h] axes.
    ``inputs`` passes unchanged to the extractor. The model owns its embedding
    and accepts its native input format, such as token IDs or token vectors.
    Each probe represents a full input sequence (bold x in the paper).
    Custom fused/rotary
    attention needs an explicit extractor; there is no guessed automatic hook.
    Inputs must already be on the model's device. Diagnostics run without grad.
    """
    with _evaluation(model):
        q, k = extractor(model, inputs)
        def array(value):
            is_complex = value.is_complex() if hasattr(value, 'is_complex') else np.iscomplexobj(value)
            if is_complex:
                raise ValueError('q/k must be real coherent coordinates')
            if hasattr(value, "detach"):
                return value.detach().to(device="cpu", dtype=__import__("torch").float64).numpy().copy()
            return np.array(value, dtype=np.float64, copy=True)
        q, k = array(q), array(k)
    if q.ndim != 4 or q.shape != k.shape or not np.isfinite(q).all() or not np.isfinite(k).all():
        raise ValueError("extractor must return finite equal-shape [probe,head,token,head_dim] arrays")
    return q, k
