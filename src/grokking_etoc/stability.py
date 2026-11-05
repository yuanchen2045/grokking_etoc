"""Confirm stable, ordered KK/QK prefix change times without a reference time.

This tracker consumes original fits; it neither fits signals nor predicts a
future event. Gain, direction, boundary flags, and ties do not affect eligibility.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import numbers

from .change_points import ChangePoint
from .localization import _integer


def _tolerance(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class StabilityConfig:
    """Persistence and maximum change-time range, in training-step units.

    ``window`` counts consecutive eligible observations and must be at least
    two. The default is 20 observations. An explicit ``tolerance_steps`` takes
    precedence; otherwise the
    tolerance freezes at ``tolerance_intervals`` times the first observation
    gap (two gaps by default). Both tolerance settings must be finite and
    nonnegative. Zero requires unchanged estimates. The first gap also freezes
    the required cadence, independently of the chosen tolerance.
    """

    window: int = 20
    tolerance_steps: float | None = None
    tolerance_intervals: float = 2.0

    def __post_init__(self):
        window = _integer(self.window, "window", minimum=1)
        if window < 2:
            raise ValueError("window must be an integer at least 2")
        object.__setattr__(self, "window", window)
        for name in ("tolerance_steps", "tolerance_intervals"):
            value = getattr(self, name)
            if value is None and name == "tolerance_steps":
                continue
            object.__setattr__(self, name, _tolerance(value, name))


class StableIntervalTracker:
    """Track stable episodes from current-prefix ``ChangePoint``s or mappings.

    Each ``update`` requires a strictly increasing nonnegative integer step.
    Both measurements must be available, both fits valid and observed at that
    step, and their integer times must obey ``0 <= kk.time < qk.time <= step``.
    No reference time, accuracy, gain, rise, direction, boundary, or tie filter
    participates in confirmation.

    A rolling window confirms once both change-time ranges are at most the
    frozen tolerance. An oversized pending range may recover as old estimates
    leave the window. During an episode, ranges instead accumulate from the
    qualifying window's start: gradual drift cannot remain stable indefinitely.
    Missing/invalid/unordered fits, an unequal cadence, or an expanded range
    beyond tolerance closes the episode at the current step. Its interval and
    ranges retain the last accepted point; ``last_stable_at`` precedes closure.
    An eligible closing point starts fresh pending persistence and cannot
    immediately reconfirm. Closed episodes are never revised.

    ``report()`` returns a detached JSON-safe snapshot without advancing state.
    ``status`` is stable while an episode is active, unstable on its closing
    update, and waiting otherwise; ``reason`` gives the current cause.
    ``current_interval`` is present only for an active episode. ``pending_count``
    is zero while active; ``current_span_kk/qk`` describe active cumulative
    ranges or the pending rolling window (None when empty). ``first_available``
    is the first confirmation step. ``first_confirmation`` freezes episode 1
    exactly as first confirmed, while ``episodes`` retains the full history,
    including subsequent accepted ranges and closure metadata.

    Each episode has ``id`` (starting at 1), ``window_started_at``,
    ``confirmed_at``, frozen ``initial_interval``, latest ``current_interval``,
    ``last_stable_at``, ``closed_at`` and ``close_reason`` (None while active),
    and ``kk_range/qk_range`` as [minimum, maximum] accepted change times.
    """

    def __init__(self, config=None):
        if config is None:
            config = StabilityConfig()
        if not isinstance(config, StabilityConfig):
            raise TypeError("config must be a StabilityConfig or None")
        self.config = config
        self._step = None
        self._cadence = None
        self._tolerance = config.tolerance_steps
        self._pending = deque(maxlen=config.window)
        self._episodes = []
        self._active = None
        self._first_confirmation = None
        self._status = "waiting"
        self._reason = "no_observations"

    @staticmethod
    def _pair(step, kk_fit, qk_fit, kk_available, qk_available):
        if not kk_available or not qk_available:
            return None, "missing_measurements"
        times = []
        for fit in (kk_fit, qk_fit):
            if isinstance(fit, ChangePoint):
                fit = fit.to_dict()
            if not isinstance(fit, Mapping) or fit.get("valid") is not True:
                return None, "invalid_fits"
            try:
                observed_at = _integer(fit.get("observed_at"), "observed_at")
            except ValueError:
                return None, "stale_fits"
            if observed_at != step:
                return None, "stale_fits"
            try:
                event = _integer(fit.get("time"), "time")
            except ValueError:
                return None, "invalid_times"
            if event > step:
                return None, "invalid_times"
            times.append(event)
        if times[0] >= times[1]:
            return None, "unordered_interval"
        return times, None

    def _pending_ranges(self):
        if not self._pending:
            return None, None
        return tuple([min(row[i] for row in self._pending),
                      max(row[i] for row in self._pending)] for i in (1, 2))

    def _within_tolerance(self, kk_range, qk_range):
        return (self._tolerance is not None
                and kk_range[1] - kk_range[0] <= self._tolerance
                and qk_range[1] - qk_range[0] <= self._tolerance)

    def _close(self, step, reason):
        self._active["closed_at"] = step
        self._active["close_reason"] = reason
        self._active = None
        self._pending.clear()

    def update(self, step, kk_fit, qk_fit, *, kk_available=True, qk_available=True):
        """Consume one current pair and return a detached report.

        A gap resets pending persistence even if neither fit is yet valid.
        Cadence/tolerance are resolved from the first two observation steps,
        not from the first two eligible fits. Invalid fit content is a rejected
        observation; invalid or repeated update steps raise ``ValueError``.
        """
        step = _integer(step, "step")
        if self._step is not None and step <= self._step:
            raise ValueError("steps must be strictly increasing")
        gap = None if self._step is None else step - self._step
        if gap is not None and self._cadence is None:
            tolerance = self._tolerance
            if tolerance is None:
                try:
                    tolerance = _tolerance(
                        self.config.tolerance_intervals * gap, "resolved tolerance")
                except OverflowError as exc:
                    raise ValueError("resolved tolerance must be finite") from exc
            self._cadence, self._tolerance = gap, tolerance
        cadence_gap = gap is not None and gap != self._cadence
        pair, rejection = self._pair(step, kk_fit, qk_fit, kk_available, qk_available)
        self._step = step
        closed_reason = None

        if cadence_gap:
            self._pending.clear()
            if self._active is not None:
                self._close(step, "cadence_gap")
                closed_reason = "cadence_gap"

        if self._active is not None:
            if rejection is None:
                ranges = tuple([min(self._active[name][0], value),
                                max(self._active[name][1], value)]
                               for name, value in zip(("kk_range", "qk_range"), pair))
                if self._within_tolerance(*ranges):
                    self._active.update(current_interval=pair, last_stable_at=step,
                                        kk_range=ranges[0], qk_range=ranges[1])
                    self._status, self._reason = "stable", "stable"
                    return self.report()
                rejection = "estimate_drift"
            self._close(step, rejection)
            closed_reason = rejection

        if pair is None:
            self._pending.clear()
        else:
            self._pending.append((step, *pair))

        if closed_reason is not None:
            self._status, self._reason = "unstable", closed_reason
            return self.report()

        self._status = "waiting"
        if pair is None:
            self._reason = "cadence_gap" if cadence_gap else rejection
        elif cadence_gap:
            self._reason = "cadence_gap"
        elif len(self._pending) < self.config.window:
            self._reason = "awaiting_window"
        else:
            kk_range, qk_range = self._pending_ranges()
            if not self._within_tolerance(kk_range, qk_range):
                self._reason = "window_span_exceeds_tolerance"
            else:
                episode = {
                    "id": len(self._episodes) + 1,
                    "window_started_at": self._pending[0][0],
                    "confirmed_at": step,
                    "initial_interval": list(pair),
                    "current_interval": list(pair),
                    "last_stable_at": step,
                    "closed_at": None,
                    "close_reason": None,
                    "kk_range": kk_range,
                    "qk_range": qk_range,
                }
                self._episodes.append(episode)
                self._active = episode
                if self._first_confirmation is None:
                    self._first_confirmation = deepcopy(episode)
                self._pending.clear()
                self._status, self._reason = "stable", "stable"
        return self.report()

    def report(self):
        """Return configuration, timing, persistence, and episode snapshots."""
        if self._active is None:
            kk_range, qk_range = self._pending_ranges()
        else:
            kk_range, qk_range = self._active["kk_range"], self._active["qk_range"]
        return deepcopy({
            "config": asdict(self.config),
            "cadence_steps": self._cadence,
            "resolved_tolerance_steps": self._tolerance,
            "observed_at": self._step,
            "status": self._status,
            "current_interval": None if self._active is None else self._active["current_interval"],
            "first_available": (None if self._first_confirmation is None
                                else self._first_confirmation["confirmed_at"]),
            "first_confirmation": self._first_confirmation,
            "episodes": self._episodes,
            "pending_count": len(self._pending),
            "current_span_kk": None if kk_range is None else kk_range[1] - kk_range[0],
            "current_span_qk": None if qk_range is None else qk_range[1] - qk_range[0],
            "reason": self._reason,
        })
