"""Experimental prefix-only KK warnings. No fitted change times or labels enter."""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import numbers

FAMILIES = ('slope', 'mean_shift', 'ewma_gap', 'slope_peak')


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def scalar(value, scale=.5):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError('KK must be a real scalar or missing')
    value = float(value)
    if math.isnan(value):
        return None
    if not math.isfinite(value) or not 0 <= value <= scale:
        raise ValueError('KK outside the declared finite scale')
    return value


@dataclass(frozen=True)
class WarningConfig:
    family: str = 'slope'
    width: int = 5
    threshold: float = .02
    warmup: int = 10
    persistence: int = 2
    scale: float = .5
    horizon: int = 20
    require_early_rise: bool = False

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError('unknown family')
        for name, minimum in [('width', 2), ('warmup', 2), ('persistence', 1), ('horizon', 1)]:
            object.__setattr__(self, name, integer(getattr(self, name), name, minimum))
        for name in ['threshold', 'scale']:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
            object.__setattr__(self, name, float(value))
        if not isinstance(self.require_early_rise, bool):
            raise ValueError('require_early_rise must be bool')


class EarlyRise:
    """Previous prototype's fixed .02/3/10 initial-rise evidence, KK only."""
    def __init__(self):
        self.baseline = None
        self.elapsed = 0
        self.count = 0
        self.confirmed_at = None

    def update(self, step, value, gap=False):
        if self.confirmed_at is not None:
            return True
        if self.baseline is None:
            if value is not None:
                self.baseline = value
            return False
        self.elapsed += 1
        if gap:
            self.count = 0
        if self.elapsed <= 10:
            self.count = self.count + 1 if value is not None and value > self.baseline + .02 else 0
            if self.count >= 3:
                self.confirmed_at = step
        return self.confirmed_at is not None


class OnlineKKWarning:
    """Consume one step and KK value; first issuance is immutable.

    score uses a known fixed scale, never a full-run maximum. event_time is
    the score's timestamp, not an estimated Grokking time. slope_peak waits
    for one subsequent declining score before confirming a local peak.
    """
    def __init__(self, config):
        if not isinstance(config, WarningConfig):
            raise TypeError('pass an explicit WarningConfig')
        self.config = config
        self.step = None
        self.cadence = None
        self.warning = None
        self.rise = EarlyRise()
        self.history = deque(maxlen=2 * config.width)
        self._reset()

    def _reset(self):
        self.history.clear()
        self.segment_count = 0
        self.fast = self.slow = None
        self.above = 0
        self.previous = None
        self.older_score = None
        self.score = self.signed_score = None

    def update(self, step, kk):
        step = integer(step, 'step')
        if self.step is not None and step <= self.step:
            raise ValueError('steps must strictly increase')
        value = scalar(kk, self.config.scale)
        delta = None if self.step is None else step - self.step
        if self.cadence is None and delta is not None:
            self.cadence = delta
        gap = delta is not None and delta != self.cadence
        self.step = step
        gate = self.rise.update(step, value, gap)
        if gap or value is None:
            self._reset()
        if value is None:
            return self.report()
        self.history.append(value)
        self.segment_count += 1
        w = self.config.width
        if self.fast is None:
            self.fast = self.slow = value
        else:
            af, al = 2 / (w + 1), 2 / (4 * w + 1)
            self.fast += af * (value - self.fast)
            self.slow += al * (value - self.slow)
        signed = None
        values = list(self.history)
        if self.config.family in ['slope', 'slope_peak'] and len(values) >= w:
            centered = [i - (w - 1) / 2 for i in range(w)]
            slope = sum(x * y for x, y in zip(centered, values[-w:])) / sum(x*x for x in centered)
            signed = slope * (w - 1) / self.config.scale
        elif self.config.family == 'mean_shift' and len(values) == 2 * w:
            signed = (sum(values[-w:]) - sum(values[:w])) / w / self.config.scale
        elif self.config.family == 'ewma_gap':
            signed = (self.fast - self.slow) / self.config.scale
        self.signed_score = signed
        self.score = None if signed is None else abs(signed)
        eligible = (self.segment_count >= self.config.warmup and self.score is not None
                    and self.cadence is not None and (gate or not self.config.require_early_rise))
        if not eligible:
            self.above = 0
            self.previous = None
            self.older_score = None
            return self.report()
        candidate = None
        if self.config.family == 'slope_peak':
            if (self.previous is not None and self.older_score is not None
                    and self.above >= self.config.persistence
                    and self.previous['score'] >= self.older_score - 1e-12
                    and self.score < self.previous['score'] - 1e-12):
                candidate = self.previous
        self.above = self.above + 1 if self.score >= self.config.threshold else 0
        if self.config.family != 'slope_peak' and self.above >= self.config.persistence:
            candidate = {'event_time': step, 'score': self.score, 'signed_score': signed}
        if candidate is not None and self.warning is None:
            self.warning = {
                'issued_at': step, 'event_time': candidate['event_time'],
                'expires_at': step + self.config.horizon * self.cadence,
                'horizon_intervals': self.config.horizon, 'cadence_steps': self.cadence,
                'score': candidate['score'],
                'direction': 'increase' if candidate['signed_score'] > 0 else 'decrease',
                'family': self.config.family,
            }
        self.older_score = None if self.previous is None else self.previous['score']
        self.previous = {'event_time': step, 'score': self.score, 'signed_score': signed}
        return self.report()

    def report(self):
        return deepcopy({'config': asdict(self.config), 'observed_at': self.step,
                         'cadence_steps': self.cadence, 'score': self.score,
                         'signed_score': self.signed_score, 'warning': self.warning,
                         'early_rise_confirmed_at': self.rise.confirmed_at})


class ClockWarning:
    """Elapsed-time baseline, optionally gated by the fixed initial KK rise."""
    def __init__(self, intervals, *, require_early_rise=False, horizon=20):
        self.intervals = integer(intervals, 'intervals', 1)
        if not isinstance(require_early_rise, bool):
            raise ValueError('require_early_rise must be bool')
        self.require_early_rise = require_early_rise
        self.horizon = integer(horizon, 'horizon', 1)
        self.first = self.last = self.cadence = None
        self.warning = None
        self.rise = EarlyRise()

    def update(self, step, kk):
        step = integer(step, 'step')
        if self.last is not None and step <= self.last:
            raise ValueError('steps must strictly increase')
        value = scalar(kk)
        if self.first is None:
            self.first = step
        gap = None if self.last is None else step - self.last
        if self.cadence is None and gap is not None:
            self.cadence = gap
        self.last = step
        gate = self.rise.update(step, value, gap is not None and gap != self.cadence)
        if (self.warning is None and self.cadence is not None
                and step >= self.first + self.intervals * self.cadence
                and (gate or not self.require_early_rise)):
            self.warning = {'issued_at': step, 'event_time': step,
                            'expires_at': step + self.horizon * self.cadence,
                            'cadence_steps': self.cadence, 'horizon_intervals': self.horizon,
                            'family': 'rise_clock' if self.require_early_rise else 'clock'}
        return {'observed_at': step, 'warning': deepcopy(self.warning), 'score': None}


class BurnInKKWarning:
    """Discard early observations before starting the chosen KK detector.

    ``burn_in_intervals`` counts intervals from the first supplied step. The
    first positive gap fixes their duration. Samples before that cutoff never
    enter score histories or early-rise state. The retained segment must still
    satisfy the configured detector's warmup and persistence. Issuance remains
    the actual current step, never the discarded or inferred event time.
    """
    def __init__(self, config, *, burn_in_intervals):
        self.burn_in_intervals = integer(burn_in_intervals, 'burn_in_intervals')
        self.detector = OnlineKKWarning(config)
        self.origin = self.last = self.cadence = None
        self.started_at = None

    def update(self, step, kk):
        step = integer(step, 'step')
        if self.last is not None and step <= self.last:
            raise ValueError('steps must strictly increase')
        value = scalar(kk, self.detector.config.scale)
        if self.origin is None:
            self.origin = step
        if self.cadence is None and self.last is not None:
            self.cadence = step - self.last
        self.last = step
        eligible = self.burn_in_intervals == 0 or (self.cadence is not None and
                    step >= self.origin + self.burn_in_intervals * self.cadence)
        if eligible:
            if self.started_at is None:
                self.started_at = step
                self.detector.cadence = self.cadence
            self.detector.update(step, value)
        return self.report()

    def report(self):
        result = self.detector.report()
        result.update(observed_at=self.last, burn_in_intervals=self.burn_in_intervals,
                      retained_start=self.started_at,
                      burn_in_until=None if self.origin is None or self.cadence is None else
                      self.origin + self.burn_in_intervals * self.cadence)
        return result
