"""Expanding-prefix two-mean SSE fits, with the original paper preset.

Minimum ten finite observations per segment; earliest numerically tied split;
the change time is the timestamp of the first observation in the right segment.
Adapted from the project's archived audit_timing.extract_event implementation.
"""
from dataclasses import asdict, dataclass
import numbers
import numpy as np


@dataclass(frozen=True)
class ChangePoint:
    observed_at: int | None
    time: int | None = None
    valid: bool = False
    reason: str = ""
    gain: float | None = None
    direction: int = 0
    n_valid: int = 0
    n_left: int = 0
    n_right: int = 0
    tie_count: int = 0
    at_left_boundary: bool = False
    at_right_boundary: bool = False

    def to_dict(self):
        return asdict(self)


def _steps(steps):
    t = np.asarray(steps)
    if t.ndim != 1 or not np.issubdtype(t.dtype, np.number) or np.iscomplexobj(t):
        raise ValueError("steps must be a one-dimensional numeric array")
    if not np.isfinite(t).all() or np.any(t < 0) or np.any(t != np.floor(t)):
        raise ValueError("steps must be finite nonnegative integers")
    if np.any(t > np.iinfo(np.int64).max):
        raise ValueError("steps exceed int64 range")
    t = t.astype(np.int64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("steps must be strictly increasing")
    return t


def fit_change_point(steps, values, *, min_segment=10, observed_at=None):
    """Fit all available finite records through observed_at; no future data.

    A fitted split is not an alarm or proof of grokking. Boundary and tie flags
    are returned, not silently discarded. Missing (NaN) samples are omitted.
    Infinite signal values are errors. Constant histories return valid=False.
    """
    if isinstance(min_segment, bool) or not isinstance(min_segment, numbers.Integral) or min_segment < 1:
        raise ValueError("min_segment must be a positive integer")
    t = _steps(steps)
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1 or y.shape != t.shape:
        raise ValueError("values and steps must be one-dimensional arrays of equal length")
    if observed_at is not None:
        cutoff = _steps([observed_at])[0]
        mask = t <= cutoff
        t, y = t[mask], y[mask]
    if np.isinf(y).any():
        raise ValueError("observed signal contains infinity")
    endpoint = int(t[-1]) if t.size else None
    valid = np.isfinite(y)
    t, y = t[valid], y[valid]
    base = dict(observed_at=endpoint, n_valid=len(y))
    if not len(y):
        return ChangePoint(**base, reason="no finite records")
    if np.ptp(y) == 0:
        return ChangePoint(**base, reason="constant trajectory")
    if len(y) < 2 * min_segment:
        return ChangePoint(**base, reason=f"fewer than {2 * min_segment} finite records")
    span = np.ptp(y)
    if not np.isfinite(span):
        raise ValueError("signal range overflows float64")
    z = (y - y.min()) / span
    z -= z.mean()
    total = float(np.dot(z, z))
    splits = np.arange(min_segment, len(y) - min_segment + 1)
    csum = np.cumsum(z)
    left_sum = csum[splits - 1]
    right_sum = csum[-1] - left_sum
    sse = total - (left_sum ** 2 / splits + right_sum ** 2 / (len(y) - splits))
    near = np.flatnonzero(sse <= sse.min() + 64 * np.finfo(float).eps * total)
    k = int(splits[near[0]])
    delta = float(y[k:].mean() - y[:k].mean())
    return ChangePoint(
        **base, time=int(t[k]) if delta != 0 else None, valid=delta != 0,
        reason="" if delta != 0 else "zero segment mean change",
        gain=float(np.clip(1 - sse[near[0]] / total, 0, 1)),
        direction=int(np.sign(delta)), n_left=k, n_right=len(y)-k,
        tie_count=len(near), at_left_boundary=k == min_segment,
        at_right_boundary=len(y)-k == min_segment,
    )


def sustained_accuracy_time(steps, accuracy, *, threshold=0.9, count=3, cadence=100):
    """Reference onset and confirmation time, for evaluation only.

    This accuracy threshold alone does not establish a memorization delay.
    The monitor does not use this function or test accuracy to choose a split.
    """
    t = _steps(steps)
    a = np.asarray(accuracy, dtype=float)
    if a.shape != t.shape or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("accuracy must contain one finite fraction in [0,1] per step")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    for name, value in [("count", count), ("cadence", cadence)]:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for i in range(len(t)-count+1):
        if np.all(a[i:i+count] >= threshold) and np.all(np.diff(t[i:i+count]) == cadence):
            return {"time": int(t[i]), "confirmed_at": int(t[i+count-1])}
    return {"time": None, "confirmed_at": None}
