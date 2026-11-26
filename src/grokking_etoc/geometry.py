"""Task-independent coordinate lifts and explicit key-pair selection.

Pairs identify input occurrences by ``(probe, token_position)``. They do not
assume discrete token labels or equal keys for repeated labels. A fixed pair
list can therefore be reused throughout training with contextual keys.
"""

from __future__ import annotations

import random

import numpy as np

from .observables import _positions, _qk_array, _theta

__all__ = ["lift_qk", "make_key_pairs", "same_step_kk_pairs"]


def lift_qk(q, k, *, odd_dimension="pad"):
    """Validate Q/K and append a zero coordinate when their dimension is odd.

    Inputs share shape ``[probes, heads, tokens, head_dim]`` = ``[N,H,S,d_h]``,
    with all axes nonempty. Any positive head count is supported. The zero extension
    preserves Euclidean inner products and distances; it is not a learned
    projection. Even dimensions are unchanged. Returned arrays use the
    observable kernels' float64 input convention.

    ``metadata['default_theta']`` is sqrt(original_dim), including when the
    coordinates are padded. Pass it explicitly to coherent observables to
    retain that scale. ``odd_dimension='error'`` rejects odd dimensions.
    """
    if odd_dimension not in ("pad", "error"):
        raise ValueError("odd_dimension must be 'pad' or 'error'.")
    q, k = _qk_array(q, "q"), _qk_array(k, "k")
    if q.shape != k.shape:
        raise ValueError("q and k must have equal [probes, heads, tokens, head_dim] shapes.")
    dimension = q.shape[-1]
    padded = bool(dimension % 2)
    if padded and odd_dimension == "error":
        raise ValueError("Odd head dimension requires odd_dimension='pad'.")
    if padded:
        zero = np.zeros(q.shape[:-1] + (1,), dtype=np.float64)
        q, k = np.concatenate((q, zero), axis=-1), np.concatenate((k, zero), axis=-1)
    return q, k, {"original_dim": dimension, "lifted_dim": q.shape[-1],
                  "padded": padded, "default_theta": float(np.sqrt(dimension))}


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _unrank_pair(rank, count):
    """Invert lexicographic unordered-pair ranks using integer arithmetic."""
    low, high = 0, count - 1
    while low + 1 < high:
        middle = (low + high) // 2
        before = middle * (2 * count - middle - 1) // 2
        if before <= rank:
            low = middle
        else:
            high = middle
    before = low * (2 * count - low - 1) // 2
    return low, low + 1 + rank - before


def make_key_pairs(n_probes, n_tokens, *, positions=None, max_pairs=4096, seed=0):
    """Return a fixed int64 ``[pairs, 2, 2]`` array of occurrence endpoints.

    Candidates connect distinct probes at the same selected token position.
    All positions are included by default. Sampling is uniform without
    replacement, capped at ``max_pairs`` across all positions, with O(cap)
    storage rather than an O(n_probes**2) candidate array. Returned pairs
    follow selected-position order, then lexicographic probe order.

    At least two probes are required. To compare positions within one probe,
    supply explicit pairs to ``same_step_kk_pairs`` instead. The seed must be
    a nonnegative integer; generate the list once and reuse it across steps.
    """
    n_probes = _positive_integer(n_probes, "n_probes")
    n_tokens = _positive_integer(n_tokens, "n_tokens")
    max_pairs = _positive_integer(max_pairs, "max_pairs")
    if max(n_probes, n_tokens) > np.iinfo(np.int64).max:
        raise ValueError("Probe and token counts must fit int64 endpoint indices.")
    if n_probes < 2:
        raise ValueError("Default key pairs require at least two probes; supply explicit pairs for within-sequence comparisons.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    selected = range(n_tokens) if positions is None else _positions(positions, n_tokens, "positions")
    pairs_per_position = n_probes * (n_probes - 1) // 2
    total = pairs_per_position * len(selected)
    count = min(max_pairs, total)
    if count == total:
        ranks = range(total)
    else:
        # Floyd sampling also supports populations larger than int64, without
        # allocating a permutation or evaluating len(range(total)).
        rng = random.Random(int(seed))
        sampled = set()
        for last in range(total - count, total):
            candidate = rng.randrange(last + 1)
            sampled.add(last if candidate in sampled else candidate)
        ranks = sorted(sampled)
    result = np.empty((count, 2, 2), dtype=np.int64)
    for row, rank in enumerate(ranks):
        position_rank, pair_rank = divmod(rank, pairs_per_position)
        left, right = _unrank_pair(pair_rank, n_probes)
        position = selected[position_rank]
        result[row] = ((left, position), (right, position))
    return result


def _key_pairs(pairs, n_probes, n_tokens):
    pairs = np.asarray(pairs)
    if pairs.ndim != 3 or pairs.shape[1:] != (2, 2) or pairs.shape[0] == 0:
        raise ValueError("pairs must have nonempty shape [pairs, 2, 2], with (probe, token) endpoints.")
    if not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("pairs must contain integer endpoint indices.")
    if (np.any(pairs < 0) or np.any(pairs[..., 0] >= n_probes)
            or np.any(pairs[..., 1] >= n_tokens)):
        raise ValueError("pairs contain out-of-range probe or token indices.")
    seen = set()
    for pair in pairs:
        left, right = tuple(map(int, pair[0])), tuple(map(int, pair[1]))
        if left == right:
            raise ValueError("pairs cannot contain a self endpoint.")
        canonical = tuple(sorted((left, right)))
        if canonical in seen:
            raise ValueError("pairs cannot repeat an unordered endpoint pair.")
        seen.add(canonical)
    return np.array(pairs, dtype=np.int64, copy=True)


def same_step_kk_pairs(k, pairs, *, theta=None, quantile=.9):
    """Pool coherent key commutators over explicit pairs and every head.

    ``k`` has shape ``[probes, heads, tokens, even_dimension]``. Each pair is
    two integer ``(probe, token_position)`` endpoints. Self endpoints and
    repeated unordered pairs are rejected, but distinct endpoints may carry
    identical vectors. The same fixed input pairs are used for every head.

    Every input pair contributes *both* directions to the pooled linear
    quantile, preserving the archived ordered-pair aggregation for equivalent
    pair sets. This matters because linear quantiles need not be invariant
    to duplication. ``pair_values`` is head-major, then supplied-pair order,
    with the two equal directional values adjacent. ``pair_count`` includes
    both directions and all heads; ``endpoint_pair_count`` counts input pairs.

    C^{KK} pair values are 2*kappa*(1-kappa), with kappa the squared coherent
    overlap; Gamma_ell^{KK}(t) is the pooled quantile Q_p.
    As in the original kernel, theta defaults to sqrt(coordinate dimension),
    finite-range overflow raises, and expm1 resolves nearly equal vectors.
    For padded Q/K, pass the scale from ``lift_qk`` explicitly.
    """
    k = _qk_array(k, "k")
    modes = _theta(theta, k.shape[-1])
    pairs = _key_pairs(pairs, k.shape[0], k.shape[2])
    if (isinstance(quantile, (bool, np.bool_)) or not np.isscalar(quantile)
            or np.iscomplexobj(quantile) or not isinstance(quantile, (int, float, np.integer, np.floating))
            or not np.isfinite(quantile) or not 0 <= quantile <= 1):
        raise ValueError("quantile must lie in [0, 1].")
    left, right = pairs[:, 0], pairs[:, 1]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        delta = k[left[:, 0], :, left[:, 1], :] - k[right[:, 0], :, right[:, 1], :]
        # Retain the archived operation order for a uniform coordinate scale.
        if np.all(modes == modes[0]):
            scaled = np.sum(delta**2, axis=-1) / (2 * modes[0])
        else:
            scaled = np.sum(delta**2 / np.repeat(modes, 2), axis=-1) / 2
        if not np.isfinite(scaled).all():
            raise FloatingPointError("Key distances exceeded finite float64 range.")
        overlap = np.exp(-scaled)
        values = 2 * overlap * (-np.expm1(-scaled))
    values = np.repeat(values.T.reshape(-1), 2)
    if not (np.isfinite(values).all() and np.all((values >= 0) & (values <= .5 + 1e-14))):
        raise ArithmeticError("Key-pair commutators exceeded their finite range.")
    return {"value": float(np.quantile(values, quantile, method="linear")),
            "pair_values": values, "pair_count": len(values), "pairs": pairs,
            "endpoint_pair_count": len(pairs), "head_count": k.shape[1],
            "quantile": float(quantile), "aggregation": "ordered_pairs_linear_quantile",
            "overlap_underflow_count": 2 * int(np.sum(overlap == 0)),
            "pair_min": float(values.min()), "pair_max": float(values.max()),
            "numeric_pass": True}
