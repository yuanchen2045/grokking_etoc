"""Retrospective interval membership using the original KK/QK change fits."""
import numbers

import numpy as np

from .change_points import _steps, fit_change_point, sustained_accuracy_time


def _integer(value, name, *, minimum=0):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Integral) or value < minimum):
        qualifier = "positive" if minimum == 1 else "nonnegative"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return int(value)


def _aligned_values(values, steps, name, step_name="steps"):
    array = np.asarray(values)
    if array.ndim != 1 or array.shape != steps.shape:
        raise ValueError(f"{name} and {step_name} must be one-dimensional arrays of equal length")
    return array


def _real_observed_values(values, name):
    if np.iscomplexobj(values):
        if np.any(values.imag != 0):
            raise ValueError(f"observed {name} must be real")
        return values.real
    if values.dtype == object:
        values = values.copy()
        for index, value in enumerate(values):
            if isinstance(value, (complex, np.complexfloating)):
                if value.imag != 0:
                    raise ValueError(f"observed {name} must be real")
                values[index] = value.real
    return values


def locate_grokking(steps, kk, qk, *, horizon=None, grokking_time=None,
                    test_accuracy=None, accuracy_steps=None,
                    accuracy_threshold=0.9, accuracy_count=3,
                    accuracy_cadence=100, min_segment=10):
    """Check ``kk.time < grokking_time < qk.time`` at an observed horizon.

    Both signals use the original two-mean SSE fit, including its boundary and
    tied solutions. None and NaN signal samples are missing measurements. No
    accuracy values or reference times participate in choosing either split.

    Supply an independent ``grokking_time`` or provide test accuracy to obtain
    a reference from ``sustained_accuracy_time``. The latter requires its full
    confirmation sequence by the requested horizon, and can use independent
    ``accuracy_steps``. Only values at or before the horizon are inspected.
    The reference criterion alone does not establish a memorization delay.

    ``horizon`` defaults to the final ETOC step (None for empty input). A
    requested horizon beyond nonempty ETOC data is an error. ``observed_at``
    reports the last included ETOC step, which can precede the horizon. A
    provided future reference is retained in ``reference.time`` but is not
    available as the top-level ``grokking_time`` or for interval membership.

    ``status`` is interval membership, not a classification of whether
    grokking exists. Missing fits or an unavailable reference are unresolved;
    equal or reversed valid bounds with an available reference are outside.
    The result contains only JSON-safe scalar values, lists, and dictionaries.
    """
    t = _steps(steps)
    min_segment = _integer(min_segment, "min_segment", minimum=1)
    if horizon is None:
        horizon = int(t[-1]) if t.size else None
    else:
        horizon = _integer(horizon, "horizon")
        if t.size and horizon > int(t[-1]):
            raise ValueError("horizon exceeds the latest available ETOC step")
    if grokking_time is not None and test_accuracy is not None:
        raise ValueError("grokking_time and test_accuracy are mutually exclusive")
    if accuracy_steps is not None and test_accuracy is None:
        raise ValueError("accuracy_steps requires test_accuracy")

    included = t <= horizon if horizon is not None else np.zeros(t.shape, dtype=bool)
    observed_steps = t[included]
    fits = {
        name: fit_change_point(
            observed_steps,
            _real_observed_values(_aligned_values(values, t, name)[included], name),
            min_segment=min_segment,
        ).to_dict()
        for name, values in (("kk", kk), ("qk", qk))
    }
    reference = {
        "source": "missing", "time": None, "confirmed_at": None,
        "threshold": None, "count": None, "cadence": None,
    }
    available_time = None
    reference_reason = "missing_reference"
    if grokking_time is not None:
        provided_time = _integer(grokking_time, "grokking_time")
        reference.update(source="provided", time=provided_time)
        if horizon is not None and provided_time <= horizon:
            available_time = provided_time
        else:
            reference_reason = "not_yet_observed"
    elif test_accuracy is not None:
        if accuracy_steps is None:
            at = t
        else:
            try:
                at = _steps(accuracy_steps)
            except ValueError as exc:
                raise ValueError(f"accuracy_steps: {exc}") from exc
        accuracy = _aligned_values(test_accuracy, at, "test_accuracy", "accuracy_steps")
        observed_accuracy = at <= horizon if horizon is not None else np.zeros(at.shape, dtype=bool)
        if (isinstance(accuracy_threshold, (bool, np.bool_))
                or not isinstance(accuracy_threshold, numbers.Real)
                or not np.isfinite(accuracy_threshold) or not 0 <= accuracy_threshold <= 1):
            raise ValueError("accuracy_threshold must be a finite number in [0,1]")
        count = _integer(accuracy_count, "accuracy_count", minimum=1)
        cadence = _integer(accuracy_cadence, "accuracy_cadence", minimum=1)
        accuracy_prefix = _real_observed_values(accuracy[observed_accuracy], "test_accuracy")
        try:
            accuracy_result = sustained_accuracy_time(
                at[observed_accuracy], accuracy_prefix,
                threshold=float(accuracy_threshold), count=count, cadence=cadence,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"observed test_accuracy: {exc}") from exc
        reference.update(
            source="sustained_test_accuracy", **accuracy_result,
            threshold=float(accuracy_threshold), count=count, cadence=cadence,
        )
        available_time = reference["time"]
        reference_reason = "accuracy_not_confirmed"

    lower, upper = fits["kk"]["time"], fits["qk"]["time"]
    valid_fits = fits["kk"]["valid"] and fits["qk"]["valid"]
    ordered = valid_fits and lower < upper
    interval = [lower, upper] if ordered else None
    inside = None
    status = "unresolved"
    if available_time is None:
        reason = reference_reason
    elif not valid_fits:
        reason = "unavailable_change_points"
    else:
        inside = bool(lower < available_time < upper)
        status = "inside" if inside else "outside"
        reason = ("inside_interval" if inside else
                  "outside_interval" if ordered else "invalid_interval_order")
    return {
        "analysis": "localization", "horizon": horizon,
        "observed_at": int(observed_steps[-1]) if observed_steps.size else None,
        "kk": fits["kk"], "qk": fits["qk"], "interval": interval,
        "grokking_time": available_time, "inside_interval": inside,
        "status": status, "reason": reason, "reference": reference,
        "comparison": "kk.time < grokking_time < qk.time",
        "min_segment": min_segment,
    }
