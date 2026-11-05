"""Naive online Grokking forecasts from the current step and KK alone."""
from dataclasses import dataclass

from .experimental.kk_warning import BurnInKKWarning, WarningConfig, integer


@dataclass(frozen=True)
class PredictionConfig:
    """Settings for the selected absolute-slope rule on KK's fixed [0, .5] scale.

    Burn-in counts cadence intervals from the first supplied step. Retained
    observations then satisfy ``warmup`` and ``persistence`` independently.
    ``horizon`` counts cadence intervals after actual warning issuance.
    """

    burn_in_intervals: int = 10
    width: int = 5
    threshold: float = .05
    warmup: int = 10
    persistence: int = 2
    horizon: int = 20

    def __post_init__(self):
        object.__setattr__(self, 'burn_in_intervals',
                           integer(self.burn_in_intervals, 'burn_in_intervals'))
        validated = self._warning_config()
        for name in ('width', 'threshold', 'warmup', 'persistence', 'horizon'):
            object.__setattr__(self, name, getattr(validated, name))

    def _warning_config(self):
        return WarningConfig(family='slope', width=self.width,
                             threshold=self.threshold, warmup=self.warmup,
                             persistence=self.persistence, horizon=self.horizon)


class OnlineGrokkingPredictor:
    """Consume increasing integer steps and KK scalars; retain the first forecast.

    ``update(step, kk)`` accepts missing KK as ``None`` or NaN. Missing values
    and gaps in the frozen cadence restart the retained detector's warmup.
    Invalid inputs raise before advancing state. The first positive step gap
    fixes cadence; no accuracy, QK, or fitted change time enters this rule.

    ``report()`` and ``update()`` return detached JSON-safe snapshots with the
    backend scores, configuration, burn-in metadata, and immutable ``warning``.
    A warning proposes the future interval ``(issued_at, expires_at]``. Its
    score is not a probability, and expiry does not classify forecast success.
    ``event_time`` is the slope score's timestamp, not predicted Grokking time.

    Status progresses from waiting to burn_in, warming_up, and monitoring.
    Once issued, a forecast stays forecast_active through its exact expiry,
    then forecast_expired. No later warning replaces it. ``new_warning`` is
    true precisely while the latest observation is the issuance observation;
    reading a report never consumes or changes it.
    """

    def __init__(self, config=None):
        if config is None:
            config = PredictionConfig()
        if not isinstance(config, PredictionConfig):
            raise TypeError('config must be a PredictionConfig')
        self.config = config
        self._backend = BurnInKKWarning(config._warning_config(),
                                        burn_in_intervals=config.burn_in_intervals)

    def update(self, step, kk):
        """Observe one step/KK pair and return the current forecast snapshot."""
        self._backend.update(step, kk)
        return self.report()

    def report(self):
        """Return a detached snapshot without advancing observation time."""
        result = self._backend.report()
        result['config']['burn_in_intervals'] = self._backend.burn_in_intervals
        warning = result['warning']
        if result['observed_at'] is None:
            status = 'waiting'
        elif warning is not None:
            status = ('forecast_active' if result['observed_at'] <= warning['expires_at']
                      else 'forecast_expired')
        elif result['retained_start'] is None:
            status = 'burn_in'
        elif (self._backend.detector.segment_count < self._backend.detector.config.warmup
              or result['score'] is None or result['cadence_steps'] is None):
            status = 'warming_up'
        else:
            status = 'monitoring'
        result.update(method='kk_slope_burnin_v1', status=status,
                      new_warning=warning is not None
                      and warning['issued_at'] == result['observed_at'])
        return result
