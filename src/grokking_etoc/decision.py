"""Prospective KK warning and independent QK response rules.

Mechanism revision v2 uses an early KK rise followed by a later fitted change.
This revision follows an initial failed replay; it is not an independent
pre-evaluation specification. The KK amplitude setting uses the raw squared
commutator scale [0, 0.5]. These are operational thresholds, not a
calibrated probability or a guarantee of grokking. Fits must come from the
current observed prefix. In particular, ``event_time`` estimates a past change;
``issued_at`` records when the warning actually became available.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import numbers
from statistics import median


def _real(value, name, *, missing=False):
    if missing and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite" + (" or None" if missing else ""))
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite" + (" or None" if missing else ""))
    return value


def _integer(value, *, minimum=0):
    return (not isinstance(value, bool) and isinstance(value, numbers.Integral)
            and value >= minimum)


@dataclass(frozen=True)
class DecisionConfig:
    """Fixed operational settings; record counts count consecutive observations.

    ``tolerance_steps=None`` freezes the tolerance at twice the first positive
    observation gap. Cadence itself is frozen at that first gap, even when an
    explicit tolerance is supplied. Any later unequal gap resets persistence.
    A zero explicit tolerance requires identical change-time estimates.
    ``min_event_shift_steps=None`` separately freezes the required progression
    at twice that same first gap. The first sustained rise must finish within
    ``early_rise_records`` observations after the completed baseline; missing
    observations consume this window and break consecutive-rise persistence.
    """

    baseline_records: int = 1
    rise_records: int = 3
    min_rise: float = 0.02
    noise_multiplier: float = 3.0
    stable_records: int = 5
    tolerance_steps: float | None = None
    min_gain: float = 0.1
    early_rise_records: int = 10
    min_event_shift_steps: float | None = None

    def __post_init__(self):
        for name in ("baseline_records", "rise_records", "stable_records", "early_rise_records"):
            value = getattr(self, name)
            if not _integer(value, minimum=1):
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        for name in ("min_rise", "noise_multiplier", "min_gain"):
            object.__setattr__(self, name, _real(getattr(self, name), name))
        if self.min_rise <= 0:
            raise ValueError("min_rise must be positive")
        if self.noise_multiplier < 0:
            raise ValueError("noise_multiplier must be nonnegative")
        if not 0 <= self.min_gain <= 1:
            raise ValueError("min_gain must be in [0, 1]")
        if self.early_rise_records < self.rise_records:
            raise ValueError("early_rise_records must be at least rise_records")
        for name in ("tolerance_steps", "min_event_shift_steps"):
            if getattr(self, name) is not None:
                value = _real(getattr(self, name), name)
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative or None")
                object.__setattr__(self, name, value)


class OnlineDecisionRule:
    """Consume one scalar observation and its two current-prefix fit dictionaries.

    ``update`` mutates state once per strictly increasing step. ``report`` is a
    detached, JSON-serializable snapshot and never advances persistence. KK
    alone determines ``forecast``; QK independently determines ``response``.
    The rule never computes an accuracy label or a response interval.

    A fit is eligible only when valid, current, uniquely minimized, interior,
    and sufficiently high gain. KK allows either direction and requires a change
    strictly after both its completed baseline and its first valid fitted change
    plus the required shift. A forecast also requires a latched early rise. Rejecting
    ties avoids treating an arbitrary earliest tied minimizer as stable timing.
    Stability means that the last ``stable_records`` consecutive eligible
    estimates have maximum minus minimum at most the frozen tolerance.
    """

    def __init__(self, config=None):
        if config is None:
            config = DecisionConfig()
        if not isinstance(config, DecisionConfig):
            raise TypeError("config must be a DecisionConfig or None")
        self.config = config
        self._step = None
        self._n_records = 0
        self._cadence = None
        self._tolerance = config.tolerance_steps
        self._event_shift = config.min_event_shift_steps
        self._baseline_values = []
        self._baseline = None
        self._rise_count = 0
        self._rise_started_at = None
        self._first_rise = None
        self._early_rise_elapsed = 0
        self._initial_change_time = None
        self._first_alert = None
        self._first_confirmation = None
        self._current_response = None
        self._kk_window = deque(maxlen=config.stable_records)
        self._qk_window = deque(maxlen=config.stable_records)
        self._kk_event = self._qk_event = None
        self._kk_rejection = self._qk_rejection = "no observations"
        self._kk_stable = self._qk_stable = False

    def _prefix_event(self, fit, step):
        if fit is None:
            return None, "missing fit"
        if fit.get("valid") is not True:
            return None, "invalid fit"
        observed_at, event = fit.get("observed_at"), fit.get("time")
        if not _integer(observed_at) or observed_at != step:
            return None, "fit is not from the current prefix"
        if not _integer(event) or event > step:
            return None, "invalid change time"
        return int(event), ""

    def _fit_event(self, fit, step, *, kk, baseline_end=None):
        event, reason = self._prefix_event(fit, step)
        if event is None:
            return None, reason
        if fit.get("at_left_boundary") is not False or fit.get("at_right_boundary") is not False:
            return None, "boundary or unspecified boundary fit"
        if not _integer(fit.get("tie_count"), minimum=1) or fit["tie_count"] != 1:
            return None, "nonunique or unspecified fit minimum"
        try:
            gain = _real(fit.get("gain"), "gain")
        except ValueError:
            return None, "invalid fit gain"
        if not 0 <= gain <= 1:
            return None, "invalid fit gain"
        if gain < self.config.min_gain:
            return None, "fit gain below threshold"
        direction = fit.get("direction")
        if (isinstance(direction, bool) or not isinstance(direction, numbers.Integral)
                or direction not in (-1, 1)):
            return None, "invalid fit direction"
        if kk and (baseline_end is None or event <= baseline_end):
            return None, "KK change does not follow the completed baseline"
        if kk and (self._initial_change_time is None or self._event_shift is None
                   or event - self._initial_change_time <= self._event_shift):
            return None, "KK change has not progressed beyond the initial fit and required shift"
        return int(event), ""

    def _stable(self, window):
        return (len(window) == self.config.stable_records and self._tolerance is not None
                and max(window) - min(window) <= self._tolerance)

    def update(self, step, kk, qk, kk_fit, qk_fit):
        """Append one observation; missing scalars are ``None``, never NaN.

        Input validation happens before state changes. Fit dictionaries with
        absent or invalid fit fields fail their eligibility gates. A missing
        scalar resets its fit window even if a supplied fit remains valid.
        """
        if not _integer(step):
            raise ValueError("step must be a nonnegative integer")
        step = int(step)
        if self._step is not None and step <= self._step:
            raise ValueError("steps must be strictly increasing")
        kk, qk = _real(kk, "kk", missing=True), _real(qk, "qk", missing=True)
        for name, fit in (("kk_fit", kk_fit), ("qk_fit", qk_fit)):
            if fit is not None and not isinstance(fit, Mapping):
                raise ValueError(f"{name} must be a fit dictionary or None")

        if self._step is not None:
            gap = step - self._step
            if self._cadence is None:
                self._cadence = gap
                if self._tolerance is None:
                    self._tolerance = 2 * gap
                if self._event_shift is None:
                    self._event_shift = 2 * gap
            elif gap != self._cadence:
                self._kk_window.clear()
                self._qk_window.clear()
                self._rise_count = 0
                self._rise_started_at = None
                if self._baseline is None:
                    self._baseline_values.clear()
                self._current_response = None
        self._step = step
        self._n_records += 1

        # Complete the baseline once, then freeze it for the rest of the run.
        if self._baseline is None:
            if kk is None:
                self._baseline_values.clear()
            else:
                self._baseline_values.append((step, kk))
                if len(self._baseline_values) == self.config.baseline_records:
                    values = [value for _, value in self._baseline_values]
                    center = median(values)
                    if not math.isfinite(center):
                        # median's even-count addition may overflow although
                        # the true midpoint of two finite values is finite.
                        ordered = sorted(values)
                        middle = len(ordered) // 2
                        center = ordered[middle - 1] / 2 + ordered[middle] / 2
                    mad = median([abs(value - center) for value in values])
                    noise = 1.4826 * mad
                    threshold = center + max(self.config.min_rise,
                                             self.config.noise_multiplier * noise)
                    statistics = {"value": center, "mad": mad, "noise_scale": noise,
                                  "rise_threshold": threshold}
                    numeric_pass = all(math.isfinite(value) for value in statistics.values())
                    self._baseline = {
                        **{name: value if math.isfinite(value) else None
                           for name, value in statistics.items()},
                        "numeric_pass": numeric_pass,
                        "reason": "" if numeric_pass else "baseline arithmetic overflow",
                        "started_at": self._baseline_values[0][0], "ended_at": step,
                        "n_records": len(values),
                    }

        baseline_end = None if self._baseline is None else self._baseline["ended_at"]
        if self._baseline is not None and step > baseline_end:
            self._early_rise_elapsed += 1
        if (kk is not None and self._baseline is not None and self._baseline["numeric_pass"]
                and step > baseline_end
                and kk > self._baseline["rise_threshold"]):
            if self._rise_count == 0:
                self._rise_started_at = step
            self._rise_count += 1
            if (self._rise_count >= self.config.rise_records and self._first_rise is None
                    and self._early_rise_elapsed <= self.config.early_rise_records):
                self._first_rise = {"started_at": self._rise_started_at, "detected_at": step}
        else:
            self._rise_count = 0
            self._rise_started_at = None

        # The anchor includes boundary, tied and low-gain valid prefix fits;
        # their later eligibility does not retroactively move this anchor.
        if self._initial_change_time is None and kk is not None:
            self._initial_change_time, _ = self._prefix_event(kk_fit, step)
        self._kk_event, self._kk_rejection = (
            (None, "missing KK measurement") if kk is None else
            (None, "baseline arithmetic overflow") if self._baseline is not None and not self._baseline["numeric_pass"] else
            self._fit_event(kk_fit, step, kk=True, baseline_end=baseline_end)
        )
        self._qk_event, self._qk_rejection = (
            (None, "missing QK measurement") if qk is None else
            self._fit_event(qk_fit, step, kk=False)
        )
        for window, event in ((self._kk_window, self._kk_event),
                              (self._qk_window, self._qk_event)):
            if event is None:
                window.clear()
            else:
                window.append(event)
        self._kk_stable = self._stable(self._kk_window)
        self._qk_stable = self._stable(self._qk_window)
        if self._kk_stable and self._first_rise is not None:
            if self._first_alert is None:
                self._first_alert = {"issued_at": step, "event_time": self._kk_event}

        if self._qk_stable:
            if self._current_response is None or self._current_response["change_time"] != self._qk_event:
                self._current_response = {"confirmed_at": step, "change_time": self._qk_event}
            if self._first_confirmation is None:
                self._first_confirmation = dict(self._current_response)
        else:
            self._current_response = None
        return self.report()

    def report(self):
        """Return immutable-history facts separately from current gate status.

        Forecast ``stable`` requires stable fits and a historical early rise;
        current KK decline is allowed. After issuance, ``revised`` means a stable
        current estimate differs from the first alert; ``unstable`` means eligible fits are not stable;
        ``lost`` means the current fit is no longer eligible.
        Response confirmation is for the currently reported stable estimate;
        ``first_confirmation`` retains the first historical confirmation.
        """
        rise = self._rise_count >= self.config.rise_records
        active = self._kk_stable and self._first_rise is not None
        if self._first_alert is None:
            status = "warmup" if self._baseline is None else "watch"
        elif active:
            status = "active" if self._kk_event == self._first_alert["event_time"] else "revised"
        elif self._kk_event is None:
            status = "lost"
        else:
            status = "unstable"
        forecast = {
            "status": status, "stable": active, "fit_stable": self._kk_stable,
            "first_alert": self._first_alert, "current_event_time": self._kk_event,
            "baseline": self._baseline, "baseline_records_seen": len(self._baseline_values),
            "first_rise": self._first_rise, "rise_count": self._rise_count,
            "sustained_rise": rise, "early_rise_detected": self._first_rise is not None,
            "early_rise_window_closed": self._early_rise_elapsed >= self.config.early_rise_records,
            "early_rise_observations_elapsed": self._early_rise_elapsed,
            "initial_change_time": self._initial_change_time,
            "required_event_shift_steps": self._event_shift,
            "eligible_fit": self._kk_event is not None,
            "fit_rejection": self._kk_rejection, "stable_fit_count": len(self._kk_window),
            "stability_span_steps": (max(self._kk_window) - min(self._kk_window)
                                     if self._kk_window else None),
        }
        response_status = ("confirmed" if self._qk_stable else
                           "lost" if self._first_confirmation is not None and self._qk_event is None else
                           "unstable" if self._first_confirmation is not None else "watch")
        response = {
            "status": response_status, "stable": self._qk_stable,
            "confirmed_at": None if self._current_response is None else self._current_response["confirmed_at"],
            "change_time": None if self._current_response is None else self._current_response["change_time"],
            "first_confirmation": self._first_confirmation,
            "current_event_time": self._qk_event, "eligible_fit": self._qk_event is not None,
            "fit_rejection": self._qk_rejection, "stable_fit_count": len(self._qk_window),
            "stability_span_steps": (max(self._qk_window) - min(self._qk_window)
                                     if self._qk_window else None),
        }
        return deepcopy({
            "rule_version": "mechanism_v2",
            "observed_at": self._step, "n_records": self._n_records,
            "config": asdict(self.config), "cadence_steps": self._cadence,
            "resolved_tolerance_steps": self._tolerance,
            "forecast": forecast, "response": response,
        })
