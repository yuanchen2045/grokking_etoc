"""Collect attention measurements, localize Grokking, and track online warnings."""
from pathlib import Path
from copy import deepcopy
import json
import numbers
import numpy as np
from .change_points import fit_change_point
from .decision import OnlineDecisionRule
from .geometry import lift_qk, make_key_pairs, same_step_kk_pairs
from .localization import locate_grokking
from .stability import StableIntervalTracker
from .stable_localization import _annotate_stable_intervals
from .prediction import OnlineGrokkingPredictor, PredictionConfig
from .traces import _validate_metrics, trace_from_records


class SignalMonitor:
    """Collect scalar ETOCs and fit the observed history for localization."""

    def __init__(self, *, min_segment=10, stability_config=None,
                 enable_prediction=False, decision_config=None, prediction_config=None):
        fit_change_point([], [], min_segment=min_segment)
        self.min_segment = int(min_segment)
        self._records = []
        self._stability = StableIntervalTracker(stability_config)
        if not isinstance(enable_prediction, bool):
            raise ValueError("enable_prediction must be a bool")
        if decision_config is not None and not enable_prediction:
            raise ValueError("decision_config requires enable_prediction=True for the experimental prototype")
        if prediction_config is not None and not isinstance(prediction_config, PredictionConfig):
            raise TypeError("prediction_config must be a PredictionConfig")
        if prediction_config is not None and enable_prediction:
            raise ValueError("Choose prediction_config or the legacy enable_prediction prototype")
        self.enable_prediction = enable_prediction
        self._decision = OnlineDecisionRule(decision_config) if enable_prediction else None
        self._predictor = OnlineGrokkingPredictor(prediction_config) if prediction_config is not None else None

    @property
    def records(self):
        return [dict(row) for row in self._records]

    def _fits(self, records=None):
        records = self._records if records is None else records
        steps = [r["step"] for r in records]
        return {
            name: fit_change_point(
                steps, [np.nan if r[name] is None else r[name] for r in records],
                min_segment=self.min_segment,
            ).to_dict()
            for name in ("qk", "kk")
        }

    def observe_signals(self, step, *, qk=None, kk=None, metrics=None):
        """Record ETOCs with optional task metrics at this same training step.

        Metrics contain train_loss, test_loss, train_accuracy or test_accuracy.
        They supply plot curves and accuracy references for evaluation.
        """
        metrics = _validate_metrics(metrics)
        if isinstance(step, bool) or not isinstance(step, numbers.Integral) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if self._records and step <= self._records[-1]["step"]:
            raise ValueError("steps must be strictly increasing")
        row = {"step": int(step), **metrics}
        for name, value in (("qk", qk), ("kk", kk)):
            if value is None:
                row[name] = None
            else:
                v = float(value)
                if not np.isfinite(v):
                    raise ValueError(f"{name} must be finite or None for a missing measurement")
                row[name] = v
        fits = self._fits([*self._records, row])
        if self._predictor is not None:
            # Update the KK warning before appending to localization history.
            self._predictor.update(int(step), kk)
        self._records.append(row)
        self._stability.update(int(step),fits['kk'],fits['qk'],
                               kk_available=row['kk'] is not None,
                               qk_available=row['qk'] is not None)
        if self._decision is not None:
            self._decision.update(int(step), kk=row["kk"], qk=row["qk"],
                                  kk_fit=fits["kk"], qk_fit=fits["qk"])
        return self.report()

    def report(self):
        fits = self._fits()
        kk, qk = fits["kk"], fits["qk"]
        interval = None
        if kk["valid"] and qk["valid"] and kk["time"] < qk["time"]:
            interval = [kk["time"], qk["time"]]
        decision = self._decision.report() if self._decision is not None else None
        forecast = decision["forecast"] if decision else None
        response = decision["response"] if decision else None
        response_interval = None
        if forecast is not None and forecast["stable"] and response["stable"]:
            lower, upper = forecast["current_event_time"], response["change_time"]
            if lower is not None and upper is not None and lower < upper:
                response_interval = [lower, upper]
        return {
            "observed_at": self._records[-1]["step"] if self._records else None,
            "n_records": len(self._records), "qk": qk, "kk": kk,
            "candidate_interval": interval,
            "interval_status": "ordered_estimates" if interval else "unresolved",
            "forecast": forecast, "response": response,
            "response_interval": response_interval,
            "prediction_enabled": self.enable_prediction or self._predictor is not None,
            "prediction": self._predictor.report() if self._predictor is not None else None,
            "stability": self._stability.report(),
            "decision_config": decision["config"] if decision else None,
            "decision_rule_version": decision["rule_version"] if decision else None,
            "resolved_tolerance_steps": decision["resolved_tolerance_steps"] if decision else None,
            "method": "expanding_prefix_two_mean_sse", "min_segment": self.min_segment,
        }

    def localize(self, *, horizon=None, grokking_time=None, test_accuracy=None,
                 accuracy_steps=None, accuracy_threshold=.9, accuracy_count=3,
                 accuracy_cadence=100):
        """Check KK < Tg < QK using the original fits, independent of predictions.

        Supply Tg directly or provide test accuracy and its measurement steps.
        By default accuracy measurements align with the stored ETOC steps.
        No prototype decision gates enter this comparison.
        """
        return locate_grokking(
            [r["step"] for r in self._records],
            [np.nan if r["kk"] is None else r["kk"] for r in self._records],
            [np.nan if r["qk"] is None else r["qk"] for r in self._records],
            horizon=horizon, grokking_time=grokking_time, test_accuracy=test_accuracy,
            accuracy_steps=accuracy_steps, accuracy_threshold=accuracy_threshold,
            accuracy_count=accuracy_count, accuracy_cadence=accuracy_cadence,
            min_segment=self.min_segment,
        )

    def save(self, path):
        """Save scalar history, optional task metrics, settings and decisions."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 2, "records": self.records, "report": self.report()}
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path

    def to_trace(self):
        """Return independent arrays for export_figures, with NaN for gaps."""
        return trace_from_records(self._records)

    def localize_stable(self, *, grokking_time=None, test_accuracy=None,
                        accuracy_steps=None, accuracy_threshold=.9,
                        accuracy_count=3, accuracy_cadence=100):
        """Check stable intervals observed so far against an independent Tg.

        The tracker selects intervals without this reference. First and current
        episodes remain separate; closing or missing episodes stay visible.
        """
        reference = self.localize(
            grokking_time=grokking_time,test_accuracy=test_accuracy,
            accuracy_steps=accuracy_steps,accuracy_threshold=accuracy_threshold,
            accuracy_count=accuracy_count,accuracy_cadence=accuracy_cadence,
        )
        return _annotate_stable_intervals(self._stability.report(),reference)


def _positions_tuple(value, name):
    if value is None:
        return None
    value = tuple(value)
    if not value or any(isinstance(x, (bool, np.bool_)) or
                        not isinstance(x, numbers.Integral) or x < 0 for x in value):
        raise ValueError(f"{name} must contain nonnegative integer positions")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must contain distinct positions")
    return tuple(int(x) for x in value)


class ETOCMonitor(SignalMonitor):
    """Measure fixed probes of a single attention layer at regular training steps.

    Pass actual q/k with shape [probe,head,token,head_dim] = [N,H,S,d_h].
    Each probe is a full input sequence (bold X in the paper); keep probe
    contents and order fixed across observations. Without probe_tokens,
    KK compares fixed pairs of probe keys at matching positions. Passing integer
    probe_tokens selects the original token-representative preset unless kk_mode
    explicitly selects fixed_pairs. The model owns its input embedding.
    """

    def __init__(self, probe_tokens=None, *, lag=100, min_segment=10, theta=None,
                 query_positions=None, key_positions=None, kk_positions=None,
                 kk_quantile=0.9, precision="auto", kk_mode=None, key_pairs=None,
                 max_key_pairs=4096, pair_seed=0, odd_dimension="pad",
                 decision_config=None, track_response=True, enable_prediction=False,
                 stability_config=None, prediction_config=None):
        super().__init__(min_segment=min_segment, stability_config=stability_config,
                         enable_prediction=enable_prediction,
                         decision_config=decision_config, prediction_config=prediction_config)
        if isinstance(lag, bool) or not isinstance(lag, numbers.Integral) or lag < 1:
            raise ValueError("lag must be a positive integer number of training steps")
        tokens = None
        if probe_tokens is not None:
            tokens = np.asarray(probe_tokens)
            if tokens.ndim != 2 or not np.issubdtype(tokens.dtype, np.integer) or not tokens.size:
                raise ValueError("probe_tokens must be a nonempty integer array [probe,token]")
            tokens = tokens.copy()
            tokens.setflags(write=False)
        if kk_mode is None:
            kk_mode = "token_representatives" if tokens is not None else "fixed_pairs"
        if kk_mode not in ("fixed_pairs", "token_representatives"):
            raise ValueError("kk_mode must be fixed_pairs or token_representatives")
        if kk_mode == "token_representatives" and (tokens is None or key_pairs is not None):
            raise ValueError("token_representatives requires probe_tokens and no key_pairs")
        if key_pairs is not None and kk_positions is not None:
            raise ValueError("Use explicit key_pairs or kk_positions, not both")
        if odd_dimension not in ("pad", "error"):
            raise ValueError("odd_dimension must be pad or error")
        if precision not in ("auto", "float64", "mpmath"):
            raise ValueError("precision must be auto, float64 or mpmath")
        if not isinstance(track_response, bool):
            raise ValueError("track_response must be a bool")
        for name, val, minimum in (("max_key_pairs", max_key_pairs, 1), ("pair_seed", pair_seed, 0)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (isinstance(kk_quantile, (bool, np.bool_)) or not isinstance(kk_quantile, numbers.Real)
                or not np.isfinite(kk_quantile) or not 0 <= kk_quantile <= 1):
            raise ValueError("kk_quantile must be a finite number in [0,1]")
        if theta is not None:
            if np.iscomplexobj(theta):
                raise ValueError("theta must be real and positive")
            theta = np.array(theta, dtype=float, copy=True)
            if theta.ndim > 1 or not theta.size or not np.isfinite(theta).all() or np.any(theta <= 0):
                raise ValueError("theta must be a positive scalar or coordinate-pair vector")
            theta.setflags(write=False)
        self.probe_tokens, self.kk_mode = tokens, kk_mode
        self.lag, self.theta = int(lag), theta
        self.query_positions = _positions_tuple(query_positions, "query_positions")
        self.key_positions = _positions_tuple(key_positions, "key_positions")
        if kk_positions is None and kk_mode == "token_representatives":
            kk_positions = (0, 1)
        self.kk_positions = _positions_tuple(kk_positions, "kk_positions")
        self.kk_quantile = float(kk_quantile)
        self.precision, self.odd_dimension = precision, odd_dimension
        self.track_response = track_response
        self.max_key_pairs, self.pair_seed = int(max_key_pairs), int(pair_seed)
        self._key_pairs = None if key_pairs is None else np.array(key_pairs, copy=True)
        if self._key_pairs is not None:
            self._key_pairs.setflags(write=False)
        self._previous = None
        self._original_shape = None
        self._lift_metadata = None
        self._effective_theta = None
        self.last_diagnostics = None

    def observe(self, step, q, k, *, metrics=None):
        """Measure attention and optionally record loss/accuracy from evaluation."""
        from .observables import temporal_qk, same_step_kk
        metrics = _validate_metrics(metrics)
        if isinstance(step, bool) or not isinstance(step, numbers.Integral) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if self._previous is not None and step - self._previous[0] != self.lag:
            raise ValueError(f"observations must be {self.lag} training steps apart")
        original_shape = np.shape(q)
        q, k, lift = lift_qk(q, k, odd_dimension=self.odd_dimension)
        if self.probe_tokens is not None and (q.shape[0], q.shape[2]) != self.probe_tokens.shape:
            raise ValueError("q/k probe and token axes must match probe_tokens")
        if self._original_shape is not None and original_shape != self._original_shape:
            raise ValueError("q/k shape must stay fixed across observations")
        for name, positions in (("query_positions", self.query_positions), ("key_positions", self.key_positions)):
            if positions is not None and max(positions) >= q.shape[2]:
                raise ValueError(f"{name} exceeds token axis")
        theta = self.theta if self.theta is not None else lift["default_theta"]
        pairs = self._key_pairs
        if self.kk_mode == "fixed_pairs":
            if pairs is None:
                pairs = make_key_pairs(q.shape[0], q.shape[2], positions=self.kk_positions,
                                       max_pairs=self.max_key_pairs, seed=self.pair_seed)
            kk = same_step_kk_pairs(k, pairs, theta=theta, quantile=self.kk_quantile)
        else:
            kk = same_step_kk(k, self.probe_tokens, positions=self.kk_positions,
                              theta=theta, quantile=self.kk_quantile)
        qk = None
        if self._previous is not None and self.track_response:
            _, prev_q, prev_k = self._previous
            qk = temporal_qk(q, k, prev_q, prev_k, lag=self.lag, theta=theta,
                             query_positions=self.query_positions, key_positions=self.key_positions,
                             precision=self.precision)
        qvalue = float(qk["value"]) if qk is not None and qk["numeric_pass"] else None
        kvalue = float(kk["value"]) if kk["numeric_pass"] else None
        super().observe_signals(step, qk=qvalue, kk=kvalue, metrics=metrics)
        self._records[-1]["qk_status"] = ("disabled" if not self.track_response else
                                         "missing_previous_observation" if qk is None else
                                         "ok" if qk["numeric_pass"] else "numerically_unresolved")
        self._records[-1]["kk_status"] = "ok" if kk["numeric_pass"] else "numerically_unresolved"
        self.last_diagnostics = {"qk": qk, "kk": kk}
        self._previous = (int(step), q.copy(), k.copy())
        self._original_shape = original_shape
        self._lift_metadata = lift
        self._effective_theta = np.asarray(theta).tolist()
        if pairs is not None:
            self._key_pairs = pairs.copy()
            self._key_pairs.setflags(write=False)
        return self.report()

    def report(self):
        result = super().report()
        result["measurement"] = {
            "lag_steps": self.lag, "theta": None if self.theta is None else self.theta.tolist(),
            "effective_theta": deepcopy(self._effective_theta),
            "query_positions": self.query_positions, "key_positions": self.key_positions,
            "kk_mode": self.kk_mode, "kk_positions": self.kk_positions,
            "kk_quantile": self.kk_quantile, "precision": self.precision,
            "track_response": self.track_response,
            "odd_dimension": self.odd_dimension, "lift": deepcopy(self._lift_metadata),
            "input_shape": self._original_shape, "max_key_pairs": self.max_key_pairs,
            "pair_seed": self.pair_seed,
            "key_pairs": None if self._key_pairs is None else self._key_pairs.tolist(),
        }
        return result

    def observe_signals(self, *args, **kwargs):
        raise TypeError("Use observe(step,q,k); use SignalMonitor to replay scalar signals")
