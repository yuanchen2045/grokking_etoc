"""Input-dependent coherent-projector observables from finite Gram matrices.

The archived arithmetic QK signal uses *all* token projectors.
For each input sequence matrix (X) in the N-probe set and each of H heads, hat(P_Q) and
hat(P_K) are token-averaged operators (no bar). With all S token positions,
hat(P_Q) = sum_i hat(P_q_i)/S and hat(P_K) = sum_mu hat(P_k_mu)/S.
hat(V_Q) = (hat(P_Q)(t) - hat(P_Q)(t-Delta))/Delta and
hat(V_K) = (hat(P_K)(t) - hat(P_K)(t-Delta))/Delta,
where Delta is ``lag``; input, layer, and head indices are suppressed here.
The local value is Tr([hat(V_Q),hat(V_K)]^dagger [hat(V_Q),hat(V_K)])
/ (2 Tr(hat(V_Q)**2) Tr(hat(V_K)**2)). Gamma_ell^{QK}(t) averages locals
over probes and heads only when every denominator resolves.
The original Delta is 100 training steps.

The archived token-representative KK signal pools ordered, distinct-token pairs independently
at positions 0 and 1 and every head, then takes the linear 90th percentile
of the unnormalized squared-commutator trace, giving Gamma_ell^{KK}(t).
Duplicate token occurrences
must have exactly equal keys at the same position and head.

Ported definitions and roundoff policy (paths are provenance, never loaded):
* output/etoc-horizon-20k-20261009/observables/extend.py: original_qk,
  qk_summary, mp_qk, kk_raw.
* output/addition-variant-screen-20261004/increments/compute_increments.py:
  weights, embed, ratio, observables.
* output/grokking-projector-otoc-20260923/projector_algebra.py: coherent_gram.
* output/addition-seed-validation-20261004/analysis/precision_recovery/
  recover_precision.py: evaluate_local, check_convergence.
* output/etoc-copy-control-20261012/exact_binary_geometry.py: geometry.
* output/key-pair-commutators-20261006/plot_key_pairs.py: pair_stat.

Float64 is tried first. If the record gate (all denominators resolved and
abs(mean) > mean estimated error) fails, ``precision='auto'`` recomputes
every local at 50 and 80 decimal digits, requiring both absolute and relative
ratio agreement <= 1e-20. An exactly unchanged increment has an undefined
normalized ratio, represented as missing. Calculations treat the source
floating-point coordinates as exact inputs.
"""

from __future__ import annotations

import numpy as np

__all__ = ["coherent_gram", "projector_commutator", "temporal_qk", "same_step_kk"]


def _real(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real.")
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite.")
    return value


def _theta(theta, dimension):
    if dimension < 2 or dimension % 2:
        raise ValueError("Coherent coordinates require a positive even dimension.")
    value = _real(np.sqrt(dimension) if theta is None else theta, "theta")
    if value.ndim == 0:
        value = np.full(dimension // 2, value.item())
    if value.shape != (dimension // 2,) or np.any(value <= 0):
        raise ValueError("theta must be positive, scalar or one value per coordinate pair.")
    return value


def _gamma(count):
    product = float(count) * np.finfo(np.float64).eps
    if product >= .5:
        raise ValueError("Array dimensions exceed the roundoff model.")
    return product / (1 - product)


def _counts(n):
    # Preserve the accepted 12-state operation counts; enlarge for longer lists.
    size = max(1., n / 12.)
    return int(np.ceil(512 * size**2)), int(np.ceil(8192 * size**3))


def coherent_gram(points, other=None, *, theta=None, return_diagnostics=False):
    """Return <points_i|other_j>, broadcasting leading batch dimensions.

    Coordinates are interleaved (q0,p0,q1,p1,...). The overlap is
    exp(-sum ||u_r-v_r||²/(4 theta_r) + i sum u_r^T J v_r/(2 theta_r)).
    Both arrays have shape (..., states, even_dimension). Scalar theta defaults
    to sqrt(dimension), matching sqrt(32) in the archived experiment.
    """
    left = _real(points, "points")
    right = left if other is None else _real(other, "other")
    if left.ndim < 2 or right.ndim < 2 or min(left.shape[-2], right.shape[-2]) == 0:
        raise ValueError("points and other need shape (..., nonempty_states, dimension).")
    if left.shape[-1] != right.shape[-1]:
        raise ValueError("points and other must have matching coordinate dimensions.")
    modes = _theta(theta, left.shape[-1])
    batch = np.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    left = np.broadcast_to(left, batch + left.shape[-2:])[..., :, None, :]
    right = np.broadcast_to(right, batch + right.shape[-2:])[..., None, :, :]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        delta = right - left
        midpoint = .5 * left + .5 * right
        scaled = delta / np.sqrt(np.repeat(modes, 2))
        distance = .25 * np.einsum("...d,...d->...", scaled, scaled)
        phase = np.sum((midpoint[..., 0::2] * delta[..., 1::2]
                        - midpoint[..., 1::2] * delta[..., 0::2]) / modes / 2, axis=-1)
        phase_scale = np.sum(
            ((.5 * np.abs(left[..., 0::2]) + .5 * np.abs(right[..., 0::2]))
             * np.abs(delta[..., 1::2])
             + (.5 * np.abs(left[..., 1::2]) + .5 * np.abs(right[..., 1::2]))
             * np.abs(delta[..., 0::2])) / modes / 2, axis=-1)
        magnitude = np.exp(-distance)
        gram = magnitude * (np.cos(phase) + 1j * np.sin(phase))
    if not all(np.isfinite(x).all() for x in (distance, phase, phase_scale, gram)):
        raise FloatingPointError("Coherent overlap arithmetic exceeded float64 range.")
    if not return_diagnostics:
        return gram
    estimate = _gamma(12 * left.shape[-1] + 32) * (1 + distance + phase_scale)
    underflow = magnitude < np.finfo(np.float64).tiny
    error = np.minimum(2., magnitude * np.minimum(estimate, 2.))
    error += np.where(underflow, np.finfo(np.float64).tiny, 0.)
    return gram, {"absolute_error_estimate": error,
                  "underflow_count": np.sum(underflow, axis=(-2, -1)),
                  "max_phase_arithmetic_scale": np.max(phase_scale, axis=(-2, -1))}


def projector_commutator(gram, a, b, *, overlap_error=None,
                         a_unchanged=None, b_unchanged=None):
    """Evaluate signed projector sums A=sum a_i P_i and B=sum b_i P_i.

    ``gram`` has shape (..., n, n); a and b are real vectors of length n.
    Coefficients may be signed. The result contains local array diagnostics;
    ``value`` is the normalized norm, ``numerator`` the raw squared norm.
    ``*_unchanged`` flags certify exactly zero operators (used for increments).
    Finite-span Gram diagonalization is exact algebra, not a Hilbert cutoff.
    """
    gram = np.asarray(gram, dtype=np.complex128)
    if gram.ndim < 2 or gram.shape[-1] == 0 or gram.shape[-2] != gram.shape[-1]:
        raise ValueError("gram must have shape (..., n, n), n > 0.")
    if not np.isfinite(gram).all():
        raise ValueError("gram must be finite.")
    n = gram.shape[-1]
    a, b = _real(a, "a"), _real(b, "b")
    if a.shape != (n,) or b.shape != (n,):
        raise ValueError("a and b must have one real coefficient per Gram state.")
    batch = gram.shape[:-2]
    overlap = np.zeros_like(gram.real) if overlap_error is None else _real(overlap_error, "overlap_error")
    overlap = np.broadcast_to(overlap, gram.shape)
    if np.any(overlap < 0):
        raise ValueError("overlap_error cannot be negative.")
    G = .5 * (gram + gram.swapaxes(-1, -2).conj())
    norm = np.max(np.sum(np.abs(G), axis=-1), axis=-1)
    if np.any(np.max(np.abs(gram - gram.swapaxes(-1, -2).conj()), axis=(-2, -1))
              > 2 * np.max(overlap, axis=(-2, -1)) + _gamma(16) * norm):
        raise ValueError("gram must be Hermitian within the overlap error estimate.")
    if np.any(np.abs(np.diagonal(G, axis1=-2, axis2=-1) - 1) >
              np.diagonal(overlap, axis1=-2, axis2=-1) + _gamma(16)):
        raise ValueError("Gram states must be normalized (unit diagonal).")
    eigenvalues, U = np.linalg.eigh(G)
    residual = np.linalg.norm(G @ U - U * eigenvalues[..., None, :], axis=(-2, -1))
    orthogonal = np.linalg.norm(U.swapaxes(-1, -2).conj() @ U - np.eye(n), axis=(-2, -1))
    overlap_max = np.max(overlap, axis=(-2, -1))
    tolerance = n * overlap_max + residual + norm * orthogonal + _gamma(64 * n + 16) * norm
    if np.any(eigenvalues[..., 0] < -tolerance):
        raise ValueError("Material negative Gram eigenvalue.")
    V = np.sqrt(np.maximum(eigenvalues, 0))[..., :, None] * U.swapaxes(-1, -2).conj()
    reconstruction = np.max(np.abs(V.swapaxes(-1, -2).conj() @ V - G), axis=(-2, -1))
    delta = overlap_max + reconstruction + _gamma(128) * norm
    purity_count, commutator_count = _counts(n)
    operators, purities, errors, zeros = [], [], [], []
    for weights, unchanged in ((a, a_unchanged), (b, b_unchanged)):
        zero = np.zeros(batch, dtype=bool) if unchanged is None else np.broadcast_to(np.asarray(unchanged, bool), batch)
        matrix = (V * weights) @ V.swapaxes(-1, -2).conj()
        purity = np.sum(np.abs(matrix)**2, axis=(-2, -1))
        error = np.sum(np.abs(weights))**2 * (2 * delta + delta**2 + _gamma(purity_count))
        if np.any(zero & (purity > error)):
            raise ValueError("An unchanged flag is inconsistent with its operator.")
        operators.append(np.where(zero[..., None, None], 0, matrix))
        purities.append(np.where(zero, 0, purity))
        errors.append(np.where(zero, 0, error))
        zeros.append(zero)
    A, B = operators
    p, r = purities
    ep, er = errors
    coefficient_product = (np.sum(np.abs(a)) * np.sum(np.abs(b)))**2
    commutator = A @ B - B @ A
    numerator = np.sum(np.abs(commutator)**2, axis=(-2, -1))
    numerator_error = (4 * coefficient_product * np.expm1(4 * np.log1p(delta))
                       + _gamma(commutator_count) * 2 * coefficient_product)
    structural = zeros[0] | zeros[1]
    numerator = np.where(structural, 0, numerator)
    numerator_error = np.where(structural, 0, numerator_error)
    denominator = 2 * p * r
    denominator_error = 2 * (p * er + r * ep + ep * er) + _gamma(16) * denominator
    valid = (np.isfinite(denominator) & (denominator > denominator_error)
             & (denominator > 0) & (p > ep) & (r > er))
    value = np.full(batch, np.nan)
    error = np.full(batch, np.nan)
    np.divide(numerator, denominator, out=value, where=valid)
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = (numerator_error / (denominator - denominator_error)
                    + np.abs(numerator) * denominator_error
                    / (denominator * (denominator - denominator_error)))
    error[...] = np.where(valid, estimate, np.nan)
    return {"value": value, "error_estimate": error,
            "denominator_resolved": valid, "reliable": valid & (np.abs(value) > error),
            "numerator": numerator, "denominator": denominator,
            "trace_a2": p, "trace_b2": r, "structural_zero": structural,
            "minimum_gram_eigenvalue": eigenvalues[..., 0],
            "negative_eigenvalue_mass": np.sum(np.maximum(-eigenvalues, 0), axis=-1),
            "precision": np.full(batch, "float64", dtype="U32")}


def _positions(positions, count, name):
    if positions is None:
        return tuple(range(count))
    result = tuple(positions)
    if (not result or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer))
                          or p < 0 or p >= count for p in result)
            or len(set(result)) != len(result)):
        raise ValueError(f"{name} must be distinct, valid nonnegative token indices.")
    return result


def _qk_array(value, name):
    value = _real(value, name)
    if value.ndim != 4 or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have shape [probes, heads, tokens, head_dim].")
    return value


def _summary(local):
    valid = bool(np.all(local["denominator_resolved"]) and np.isfinite(local["value"]).all())
    value = float(np.mean(local["value"])) if valid else float("nan")
    error = float(np.mean(local["error_estimate"])) if valid else float("inf")
    return {"value": value, "error_estimate": error, "denominator_resolved": valid,
            "numeric_pass": bool(valid and abs(value) > error),
            "local_reliable_fraction": float(np.mean(local["reliable"])),
            "min_denominator": float(np.min(local["denominator"]))}


def _dyadic_geometry(points):
    """Exact binary-float quadratic forms, before any mpmath rounding."""
    ratios = [[float(x).as_integer_ratio() for x in row] for row in points]
    denominator = max(d for row in ratios for _, d in row)
    z = [[n * (denominator // d) for n, d in row] for row in ratios]
    entries = []
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            delta = [b - a for a, b in zip(z[i], z[j])]
            midpoint2 = [a + b for a, b in zip(z[i], z[j])]
            distance, phase, scale = [], [], []
            for d in range(0, points.shape[-1], 2):
                distance.append(delta[d]**2 + delta[d + 1]**2)
                phase.append(midpoint2[d] * delta[d + 1] - midpoint2[d + 1] * delta[d])
                scale.append((abs(z[i][d]) + abs(z[j][d])) * abs(delta[d + 1])
                             + (abs(z[i][d + 1]) + abs(z[j][d + 1])) * abs(delta[d]))
            entries.append((i, j, distance, phase, scale))
    return denominator**2, entries


def _mp_evaluate(geometry, modes, nq, nk, lag, dps):
    import mpmath as mp

    def exact(value):
        numerator, denominator = float(value).as_integer_ratio()
        return mp.mpf(numerator) / denominator

    with mp.workdps(dps):
        def gamma(count):
            return count * mp.eps / (1 - count * mp.eps)

        def trace_product(left, right):
            return mp.fsum(left[i, j] * right[j, i]
                           for i in range(left.rows) for j in range(left.cols))

        dsq, entries = geometry
        theta = [exact(x) for x in modes]
        n = 2 * (nq + nk)
        gram, delta = mp.eye(n), mp.mpf(0)
        for i, j, distance_n, phase_n, scale_n in entries:
            distance = mp.fsum(mp.mpf(x) / t for x, t in zip(distance_n, theta)) / (4 * dsq)
            phase = mp.fsum(mp.mpf(x) / t for x, t in zip(phase_n, theta)) / (4 * dsq)
            scale = mp.fsum(mp.mpf(x) / t for x, t in zip(scale_n, theta)) / (4 * dsq)
            magnitude = mp.exp(-distance)
            entry = magnitude * mp.mpc(mp.cos(phase), mp.sin(phase))
            gram[i, j], gram[j, i] = entry, mp.conj(entry)
            delta = max(delta, magnitude * gamma(12 * 2 * len(theta) + 32) * (1 + distance + scale))
        qa, kb = [1] * nq + [-1] * nq, [1] * nk + [-1] * nk

        def block(rows, cols, weights):
            return mp.matrix([[weights[i] * gram[r, c] for c in cols] for i, r in enumerate(rows)])

        qi, ki = range(2 * nq), range(2 * nq, n)
        qq, qk = block(qi, qi, qa), block(qi, ki, qa)
        kq, kk = block(ki, qi, kb), block(ki, ki, kb)
        first = trace_product(qq * qk, kk * kq)
        mixed = qk * kq
        second = trace_product(mixed, mixed)
        raw = 2 * (first - second)
        numerator = mp.re(raw)
        p, r = mp.re(trace_product(qq, qq)), mp.re(trace_product(kk, kk))
        purity_count, commutator_count = _counts(n)
        ep = (2 * nq)**2 * (2 * delta + delta**2 + gamma(purity_count))
        er = (2 * nk)**2 * (2 * delta + delta**2 + gamma(purity_count))
        product = ((2 * nq) * (2 * nk))**2
        ne = 4 * product * mp.expm1(4 * mp.log1p(delta)) + gamma(commutator_count) * 2 * product
        denominator = 2 * p * r
        de = 2 * (p * er + r * ep + ep * er) + gamma(16) * denominator
        if not (p > ep and r > er and denominator > de):
            raise ArithmeticError("50/80-digit precision could not resolve the QK denominator.")
        if numerator < -ne or abs(mp.im(raw)) > ne:
            raise ArithmeticError("High-precision commutator exceeds its roundoff estimate.")
        value = numerator / denominator
        error = ne / (denominator - de) + abs(numerator) * de / (denominator * (denominator - de))
        if not -error <= value <= 1 + error:
            raise ArithmeticError("High-precision normalized commutator is outside its range.")
        qscale, kscale = nq * exact(lag), nk * exact(lag)
        return {"value": +value, "error_estimate": +error,
                "numerator": numerator / (qscale * kscale)**2,
                "trace_a2": p / qscale**2, "trace_b2": r / kscale**2,
                "denominator": denominator / (qscale * kscale)**2}


def _high_precision(points, modes, nq, nk, lag):
    import mpmath as mp

    geometry = _dyadic_geometry(points)
    low = _mp_evaluate(geometry, modes, nq, nk, lag, 50)
    high = _mp_evaluate(geometry, modes, nq, nk, lag, 80)
    with mp.workdps(80):
        difference = abs(low["value"] - high["value"])
        scale = max(abs(low["value"]), abs(high["value"]))
        relative = difference / scale if scale else mp.mpf(0)
        if difference > mp.mpf("1e-20") or relative > mp.mpf("1e-20"):
            raise ArithmeticError("QK 50/80-digit absolute/relative convergence failed.")
        result = {name: float(value) for name, value in high.items()}
        num, den = result["value"].as_integer_ratio()
        result["error_estimate"] = float(high["error_estimate"] + difference
                                          + abs(mp.mpf(num) / den - high["value"]))
        result.update(denominator_resolved=True,
                      reliable=bool(abs(high["value"]) > high["error_estimate"]),
                      precision="mpmath50/80")
        return result


def temporal_qk(q, k, previous_q, previous_k, *, lag=100, theta=None,
                query_positions=None, key_positions=None, precision="auto"):
    """Compute the temporal QK record and per-probe/head ``locals``.

    Inputs have shape [probes, heads, tokens, head_dim] = [N,H,S,d_h].
    Current and previous arrays represent the same fixed input sequences in
    the same order. Previous arrays must be from exactly Delta (``lag``)
    training steps earlier; callers manage step IDs.
    All tokens are included by default, preserving the archived three-token
    experiment. Explicit subsets define a different mixture and are reported.
    ``precision`` is 'auto', 'float64', or 'mpmath' (force 50/80-digit checks).
    Undefined denominators yield NaN, never selective omission from the mean.
    """
    q, k = _qk_array(q, "q"), _qk_array(k, "k")
    pq, pk = _qk_array(previous_q, "previous_q"), _qk_array(previous_k, "previous_k")
    if q.shape != pq.shape or k.shape != pk.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Current/previous shapes and Q/K probe, head, dimension axes must match.")
    if isinstance(lag, (bool, np.bool_)) or not np.isscalar(lag) or not np.isfinite(lag) or lag <= 0:
        raise ValueError("lag must be finite and positive.")
    if precision not in ("auto", "float64", "mpmath"):
        raise ValueError("precision must be 'auto', 'float64', or 'mpmath'.")
    modes = _theta(theta, q.shape[-1])
    qpos = _positions(query_positions, q.shape[-2], "query_positions")
    kpos = _positions(key_positions, k.shape[-2], "key_positions")
    q, pq = q[:, :, qpos, :], pq[:, :, qpos, :]
    k, pk = k[:, :, kpos, :], pk[:, :, kpos, :]
    nq, nk = len(qpos), len(kpos)
    points = np.concatenate([q, pq, k, pk], axis=-2)
    gram, diagnostics = coherent_gram(points, theta=modes, return_diagnostics=True)
    a, b = np.zeros((2, 2 * (nq + nk)))
    a[:nq], a[nq:2 * nq] = 1 / nq / lag, -1 / nq / lag
    b[2 * nq:2 * nq + nk], b[2 * nq + nk:] = 1 / nk / lag, -1 / nk / lag
    local = projector_commutator(gram, a, b, overlap_error=diagnostics["absolute_error_estimate"],
                                 a_unchanged=np.all(q == pq, axis=(-2, -1)),
                                 b_unchanged=np.all(k == pk, axis=(-2, -1)))
    summary = _summary(local)
    repaired = 0
    if precision == "mpmath" or (precision == "auto" and not summary["numeric_pass"]):
        for index in np.ndindex(q.shape[:2]):
            if local["structural_zero"][index]:
                continue
            result = _high_precision(points[index], modes, nq, nk, lag)
            for name, value in result.items():
                local[name][index] = value
            repaired += 1
        summary = _summary(local)
    return {**summary, "locals": local, "precision_repaired_count": repaired,
            "lag": float(lag), "query_positions": qpos, "key_positions": kpos,
            "gate": "abs(mean)>mean_error; all local denominators resolved"}


def same_step_kk(k, probe_tokens, *, positions=(0, 1), theta=None, quantile=.9):
    """Pool ordered unequal-token key pairs, returning the linear quantile.

    Each token label contributes its first representative at each requested
    position. Every duplicate occurrence must have exactly the same key for
    each head; context-dependent duplicate keys raise ValueError. Position,
    head, then row-major ordered off-diagonal pair determine pair_values order.
    Each C^{KK} pair value is the raw squared-commutator trace
    2*kappa*(1-kappa), where kappa is the squared coherent overlap.
    Gamma_ell^{KK}(t) is its pooled quantile Q_p. Its range is [0, 1/2].
    """
    k = _qk_array(k, "k")
    tokens = _real(probe_tokens, "probe_tokens")
    if tokens.shape != (k.shape[0], k.shape[2]) or np.any(tokens != np.floor(tokens)):
        raise ValueError("probe_tokens must contain integer labels with shape [probes, tokens].")
    modes = _theta(theta, k.shape[-1])
    selected = _positions(positions, k.shape[-2], "positions")
    if not np.isscalar(quantile) or not np.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError("quantile must lie in [0, 1].")
    pairs, counts = [], []
    duplicate_error, underflows = 0., 0
    for pos in selected:
        labels, indices = np.unique(tokens[:, pos], return_index=True)
        counts.append(len(indices))
        if len(indices) < 2:
            raise ValueError(f"Position {pos} needs at least two unique token labels.")
        mask = ~np.eye(len(indices), dtype=bool)
        for head in range(k.shape[1]):
            cloud = k[indices, head, pos, :]
            for j, label in enumerate(labels):
                error = float(np.max(np.abs(k[tokens[:, pos] == label, head, pos, :] - cloud[j])))
                duplicate_error = max(duplicate_error, error)
            if duplicate_error != 0:
                raise ValueError("The same token has unequal input key vectors at a position/head; "
                                 "the archived KK representative-pair definition does not apply.")
            delta = cloud[:, None, :] - cloud[None, :, :]
            # Uniform modes preserve the archived operation order exactly.
            if np.all(modes == modes[0]):
                scaled = np.sum(delta**2, axis=-1)[mask] / (2 * modes[0])
            else:
                scaled = np.sum(delta**2 / np.repeat(modes, 2), axis=-1)[mask] / 2
            if not np.isfinite(scaled).all():
                raise FloatingPointError("Key distances exceeded finite float64 range.")
            overlap = np.exp(-scaled)
            values = 2 * overlap * (-np.expm1(-scaled))
            underflows += int(np.sum(overlap == 0))
            pairs.append(values)
    values = np.concatenate(pairs)
    if not (np.isfinite(values).all() and np.all((values >= 0) & (values <= .5 + 1e-14))):
        raise ArithmeticError("Key-pair commutators exceeded their finite range.")
    return {"value": float(np.quantile(values, quantile, method="linear")),
            "pair_values": values, "pair_count": len(values), "unique_counts": tuple(counts),
            "positions": selected, "quantile": float(quantile),
            "duplicate_key_max_error": duplicate_error,
            "overlap_underflow_count": underflows, "pair_min": float(values.min()),
            "pair_max": float(values.max()), "numeric_pass": True}
