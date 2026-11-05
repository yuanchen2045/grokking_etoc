"""Synthetic stability checks; no archived trajectories or references are read."""
from dataclasses import FrozenInstanceError
import inspect
import json
import unittest

import numpy as np

from grokking_etoc.change_points import ChangePoint
from grokking_etoc.stability import StabilityConfig, StableIntervalTracker


def fit(step, event, **changes):
    result = ChangePoint(observed_at=step, time=event, valid=True).to_dict()
    result.update(changes)
    return result


def update(tracker, step, kk=2, qk=5, **kwargs):
    return tracker.update(step, fit(step, kk), fit(step, qk), **kwargs)


def confirmed(*, window=3, tolerance=0):
    tracker = StableIntervalTracker(StabilityConfig(window, tolerance))
    for step in range(10, 10 + window):
        report = update(tracker, step)
    assert report["status"] == "stable"
    return tracker


class StabilityConfigTests(unittest.TestCase):
    def test_frozen_defaults(self):
        config = StabilityConfig()
        self.assertEqual(config, StabilityConfig(20, None, 2.0))
        with self.assertRaises(FrozenInstanceError):
            config.window = 3
        with self.assertRaises(TypeError):
            StableIntervalTracker({"window": 3})

    def test_invalid_windows(self):
        for value in (None, True, False, 0, 1, -2, 2.0, 2.5, "3", np.bool_(True)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                StabilityConfig(window=value)

    def test_invalid_tolerances(self):
        for name in ("tolerance_steps", "tolerance_intervals"):
            for value in (True, False, -1, "1", float("nan"), float("inf"),
                          float("-inf"), 1j, 10 ** 400, np.bool_(False)):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    StabilityConfig(**{name: value})
        with self.assertRaises(ValueError):
            StabilityConfig(tolerance_intervals=None)

    def test_numpy_config_is_json_safe(self):
        tracker = StableIntervalTracker(StabilityConfig(np.int64(3), np.float64(0), np.int64(2)))
        self.assertIs(type(tracker.config.window), int)
        self.assertIs(type(tracker.config.tolerance_steps), float)
        json.dumps(tracker.report(), allow_nan=False)

    def test_explicit_tolerance_takes_precedence(self):
        tracker = StableIntervalTracker(StabilityConfig(2, 0, 100))
        update(tracker, 10)
        report = update(tracker, 20)
        self.assertEqual(report["cadence_steps"], 10)
        self.assertEqual(report["resolved_tolerance_steps"], 0)
        self.assertEqual(report["status"], "stable")


class StableIntervalTests(unittest.TestCase):
    def test_empty_report_schema(self):
        report = StableIntervalTracker().report()
        self.assertEqual(set(report), {
            "config", "cadence_steps", "resolved_tolerance_steps", "observed_at",
            "status", "current_interval", "first_available", "first_confirmation",
            "episodes", "pending_count", "current_span_kk", "current_span_qk", "reason",
        })
        self.assertEqual(report["status"], "waiting")
        self.assertEqual(report["reason"], "no_observations")
        self.assertEqual(report["episodes"], [])
        for name in ("observed_at", "first_available", "first_confirmation", "current_interval",
                     "cadence_steps", "resolved_tolerance_steps", "current_span_kk", "current_span_qk"):
            self.assertIsNone(report[name])

    def test_default_plateau_waits_for_all_twenty_observations(self):
        tracker = StableIntervalTracker()
        for step in range(10, 29):
            report = update(tracker, step)
            self.assertEqual(report["status"], "waiting")
            self.assertIsNone(report["first_confirmation"])
            self.assertEqual(report["pending_count"], step - 9)
        report = update(tracker, 29)
        self.assertEqual(report["status"], "stable")
        self.assertEqual(report["first_available"], 29)
        self.assertEqual(report["resolved_tolerance_steps"], 2)
        self.assertEqual(report["pending_count"], 0)
        self.assertEqual(report["first_confirmation"], {
            "id": 1, "window_started_at": 10, "confirmed_at": 29,
            "initial_interval": [2, 5], "current_interval": [2, 5],
            "last_stable_at": 29, "closed_at": None, "close_reason": None,
            "kk_range": [2, 2], "qk_range": [5, 5],
        })

    def test_plateau_continues_without_new_confirmation(self):
        tracker = confirmed()
        for step in range(13, 33):
            report = update(tracker, step)
            self.assertEqual(report["status"], "stable")
            self.assertEqual(len(report["episodes"]), 1)
        self.assertEqual(report["episodes"][0]["last_stable_at"], 32)
        self.assertEqual(report["first_confirmation"]["last_stable_at"], 12)

    def test_qualifying_window_can_vary_and_initial_interval_is_current_pair(self):
        tracker = StableIntervalTracker(StabilityConfig(3, 2))
        update(tracker, 10, 1, 5)
        update(tracker, 11, 3, 7)
        report = update(tracker, 12, 2, 6)
        episode = report["episodes"][0]
        self.assertEqual(episode["kk_range"], [1, 3])
        self.assertEqual(episode["qk_range"], [5, 7])
        self.assertEqual(episode["initial_interval"], [2, 6])
        self.assertEqual(report["current_span_kk"], 2)
        self.assertEqual(report["current_span_qk"], 2)

    def test_pending_oversized_range_recovers_as_window_rolls(self):
        tracker = StableIntervalTracker(StabilityConfig(3, 0))
        update(tracker, 10, 1, 5)
        update(tracker, 11, 2, 6)
        report = update(tracker, 12, 2, 6)
        self.assertEqual(report["status"], "waiting")
        self.assertEqual(report["pending_count"], 3)
        self.assertEqual(report["reason"], "window_span_exceeds_tolerance")
        self.assertEqual(report["current_span_kk"], 1)
        report = update(tracker, 13, 2, 6)
        self.assertEqual(report["status"], "stable")
        self.assertEqual(report["episodes"][0]["window_started_at"], 11)

    def test_moving_estimates_close_then_require_fresh_full_window(self):
        tracker = confirmed(tolerance=1)
        before = tracker.report()["first_confirmation"]
        report = update(tracker, 13, 3, 6)
        self.assertEqual(report["current_interval"], [3, 6])
        self.assertEqual(report["episodes"][0]["initial_interval"], [2, 5])
        report = update(tracker, 14, 4, 7)
        self.assertEqual(report["status"], "unstable")
        self.assertEqual(report["reason"], "estimate_drift")
        self.assertIsNone(report["current_interval"])
        self.assertEqual(report["pending_count"], 1)
        closed = report["episodes"][0]
        self.assertEqual(closed["last_stable_at"], 13)
        self.assertEqual(closed["closed_at"], 14)
        self.assertEqual(closed["current_interval"], [3, 6])
        self.assertEqual(closed["kk_range"], [2, 3])
        self.assertEqual(closed["qk_range"], [5, 6])
        self.assertEqual(update(tracker, 15, 4, 7)["status"], "waiting")
        report = update(tracker, 16, 4, 7)
        self.assertEqual(report["status"], "stable")
        self.assertEqual(report["episodes"][1]["confirmed_at"], 16)
        self.assertEqual(report["episodes"][1]["window_started_at"], 14)
        self.assertEqual(report["first_confirmation"], before)
        self.assertEqual(report["episodes"][0], closed)
        self.assertEqual(report["first_available"], 12)

    def test_gradual_drift_uses_cumulative_ranges(self):
        tracker = StableIntervalTracker(StabilityConfig(3, 2))
        for step, lower in ((10, 1), (11, 2), (12, 3)):
            report = update(tracker, step, lower, lower + 4)
        self.assertEqual(report["status"], "stable")
        # Every three-point rolling range would still fit tolerance=2.
        report = update(tracker, 13, 4, 8)
        self.assertEqual(report["status"], "unstable")
        self.assertEqual(report["episodes"][0]["close_reason"], "estimate_drift")
        self.assertEqual(report["episodes"][0]["last_stable_at"], 12)

    def test_both_ranges_must_pass_independently(self):
        for moving in ("kk", "qk"):
            with self.subTest(moving=moving):
                tracker = confirmed(tolerance=1)
                report = update(tracker, 13, 4 if moving == "kk" else 2,
                                7 if moving == "qk" else 5)
                self.assertEqual(report["status"], "unstable")
                self.assertEqual(report["reason"], "estimate_drift")

    def test_order_swap_and_equal_bounds_close_and_clear_pending(self):
        for bounds in ((5, 2), (3, 3)):
            with self.subTest(bounds=bounds):
                tracker = confirmed()
                report = update(tracker, 13, *bounds)
                self.assertEqual(report["status"], "unstable")
                self.assertEqual(report["reason"], "unordered_interval")
                self.assertEqual(report["pending_count"], 0)
                self.assertEqual(report["episodes"][0]["last_stable_at"], 12)
                self.assertEqual(update(tracker, 14)["pending_count"], 1)

    def test_missing_measurements_reject_otherwise_valid_fits(self):
        for flags in ({"kk_available": False}, {"qk_available": False},
                      {"kk_available": False, "qk_available": False}):
            with self.subTest(flags=flags):
                tracker = confirmed()
                report = update(tracker, 13, **flags)
                self.assertEqual(report["status"], "unstable")
                self.assertEqual(report["reason"], "missing_measurements")
                self.assertEqual(report["pending_count"], 0)
                self.assertEqual(report["episodes"][0]["closed_at"], 13)

    def test_missing_measurement_resets_pending_window(self):
        tracker = StableIntervalTracker(StabilityConfig(3, 0))
        update(tracker, 10)
        update(tracker, 11)
        report = update(tracker, 12, qk_available=False)
        self.assertEqual(report["status"], "waiting")
        self.assertEqual(report["pending_count"], 0)
        self.assertEqual(update(tracker, 13)["pending_count"], 1)
        self.assertEqual(update(tracker, 14)["status"], "waiting")
        self.assertEqual(update(tracker, 15)["status"], "stable")

    def test_gap_closes_active_and_freezes_cadence_and_tolerance(self):
        tracker = StableIntervalTracker(StabilityConfig(window=3))
        for step in (10, 12, 14):
            update(tracker, step)
        report = update(tracker, 18)
        self.assertEqual(report["status"], "unstable")
        self.assertEqual(report["reason"], "cadence_gap")
        self.assertEqual(report["cadence_steps"], 2)
        self.assertEqual(report["resolved_tolerance_steps"], 4)
        self.assertEqual(report["pending_count"], 1)
        self.assertEqual(report["episodes"][0]["last_stable_at"], 14)
        self.assertEqual(update(tracker, 20)["status"], "waiting")
        report = update(tracker, 22)
        self.assertEqual(report["status"], "stable")
        self.assertEqual(report["episodes"][1]["window_started_at"], 18)

    def test_gap_clears_pending_and_cannot_change_required_cadence(self):
        tracker = StableIntervalTracker(StabilityConfig(3, 0))
        update(tracker, 10)
        update(tracker, 11)
        report = update(tracker, 13)
        self.assertEqual(report["pending_count"], 1)
        self.assertEqual(report["reason"], "cadence_gap")
        for step in (15, 17, 19):
            report = update(tracker, step)
            self.assertEqual(report["pending_count"], 1)
            self.assertEqual(report["status"], "waiting")
            self.assertEqual(report["cadence_steps"], 1)

    def test_invalid_observations_still_determine_first_cadence(self):
        tracker = StableIntervalTracker(StabilityConfig(window=2))
        tracker.update(0, None, None)
        report = tracker.update(5, None, None)
        self.assertEqual(report["cadence_steps"], 5)
        self.assertEqual(report["resolved_tolerance_steps"], 10)
        update(tracker, 10)
        self.assertEqual(update(tracker, 15)["status"], "stable")

    def test_invalid_fits_close_without_exceptions(self):
        invalid = [None, {}, [], {"valid": False}, {"valid": 1}]
        for bad in invalid:
            for side in ("kk", "qk"):
                with self.subTest(bad=bad, side=side):
                    tracker = confirmed()
                    report = tracker.update(13, bad if side == "kk" else fit(13, 2),
                                            bad if side == "qk" else fit(13, 5))
                    self.assertEqual(report["status"], "unstable")
                    self.assertEqual(report["reason"], "invalid_fits")
                    self.assertEqual(report["pending_count"], 0)

    def test_stale_or_invalid_prefix_endpoint_rejected(self):
        for endpoint in (12, 14, None, 13.0, True, -1, "13"):
            with self.subTest(endpoint=endpoint):
                tracker = confirmed()
                report = tracker.update(13, fit(13, 2, observed_at=endpoint), fit(13, 5))
                self.assertEqual(report["reason"], "stale_fits")
                self.assertEqual(report["status"], "unstable")

    def test_invalid_change_times_rejected(self):
        for event in (None, -1, 2.0, True, float("nan"), float("inf"), "2", 14):
            for side in ("kk", "qk"):
                with self.subTest(event=event, side=side):
                    tracker = confirmed()
                    report = tracker.update(13, fit(13, event if side == "kk" else 2),
                                            fit(13, event if side == "qk" else 5))
                    self.assertEqual(report["reason"], "invalid_times")
                    self.assertEqual(report["status"], "unstable")

    def test_zero_and_current_step_change_times_allowed(self):
        tracker = StableIntervalTracker(StabilityConfig(2, 1))
        update(tracker, 0, 0, 0)
        self.assertEqual(update(tracker, 1, 0, 1)["status"], "waiting")
        report = update(tracker, 2, 0, 2)
        self.assertEqual(report["status"], "stable")
        self.assertEqual(report["current_interval"], [0, 2])

    def test_low_gain_boundary_ties_and_directions_do_not_filter(self):
        tracker = StableIntervalTracker(StabilityConfig(3, 0))
        for step in (10, 11, 12):
            kk = fit(step, 2, gain=0.0, direction=-1, tie_count=100,
                     at_left_boundary=True, at_right_boundary=True)
            qk = fit(step, 5, gain=None, direction=0, tie_count=0,
                     at_left_boundary=True, at_right_boundary=True)
            report = tracker.update(step, kk, qk)
        self.assertEqual(report["status"], "stable")
        self.assertEqual(report["current_interval"], [2, 5])

    def test_change_point_objects_and_numpy_integer_fields(self):
        tracker = StableIntervalTracker(StabilityConfig(2, 0))
        for step in (10, 11):
            report = tracker.update(np.int64(step),
                                    ChangePoint(np.int64(step), np.int64(2), True),
                                    ChangePoint(np.int64(step), np.int64(5), True))
        self.assertEqual(report["status"], "stable")
        json.dumps(report, allow_nan=False)

    def test_report_idempotence_and_nested_deep_copies(self):
        tracker = confirmed()
        before = tracker.report()
        altered = tracker.report()
        altered["config"]["window"] = 100
        altered["current_interval"][0] = -10
        altered["first_confirmation"]["initial_interval"][0] = -20
        altered["episodes"][0]["kk_range"][0] = -30
        altered["episodes"].append({})
        self.assertEqual(tracker.report(), before)
        self.assertEqual(tracker.report(), tracker.report())
        update(tracker, 13)
        self.assertEqual(before["episodes"][0]["last_stable_at"], 12)
        self.assertEqual(before["current_interval"], [2, 5])

    def test_mutated_input_cannot_revise_episode(self):
        tracker = StableIntervalTracker(StabilityConfig(2, 0))
        update(tracker, 10)
        kk, qk = fit(11, 2), fit(11, 5)
        report = tracker.update(11, kk, qk)
        kk["time"], qk["time"] = 9, 10
        self.assertEqual(tracker.report(), report)

    def test_closed_episodes_and_first_confirmation_never_replaced(self):
        tracker = confirmed()
        first = tracker.report()["first_confirmation"]
        update(tracker, 13, qk_available=False)
        closed = tracker.report()["episodes"][0]
        for step in (14, 15, 16):
            report = update(tracker, step, 6, 9)
        self.assertEqual(report["episodes"][1]["id"], 2)
        self.assertEqual(report["first_confirmation"], first)
        self.assertEqual(report["episodes"][0], closed)
        self.assertEqual(report["first_available"], 12)
        self.assertEqual(report["current_interval"], [6, 9])

    def test_invalid_update_step_does_not_mutate_tracker(self):
        tracker = confirmed()
        before = tracker.report()
        for step in (12, 11, -1, None, True, 13.0, "13", float("inf")):
            with self.subTest(step=step), self.assertRaises(ValueError):
                tracker.update(step, None, None)
            self.assertEqual(tracker.report(), before)

    def test_step_unit_rescaling_preserves_all_transitions(self):
        pairs = [(2, 5), (3, 6), (4, 7), (5, 8), (5, 8), (5, 8),
                 (8, 5), (1, 5), (1, 5), (1, 5), (1, 5)]
        steps = [10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21]
        base = StableIntervalTracker(StabilityConfig(window=3))
        scaled = StableIntervalTracker(StabilityConfig(window=3))
        temporal_keys = {
            "cadence_steps", "resolved_tolerance_steps", "observed_at", "first_available",
            "current_span_kk", "current_span_qk", "window_started_at", "confirmed_at",
            "last_stable_at", "closed_at",
        }
        interval_keys = {"initial_interval", "current_interval", "kk_range", "qk_range"}

        def rescale(report):
            if isinstance(report, list):
                return [rescale(item) for item in report]
            if not isinstance(report, dict):
                return report
            result = {}
            for key, value in report.items():
                if value is not None and key in temporal_keys:
                    result[key] = value / 100
                elif value is not None and key in interval_keys:
                    result[key] = [number / 100 for number in value]
                else:
                    result[key] = rescale(value)
            return result

        for step, (kk, qk) in zip(steps, pairs):
            expected = update(base, step, kk, qk)
            actual = update(scaled, step * 100, kk * 100, qk * 100)
            self.assertEqual(rescale(actual), expected)

    def test_custom_interval_tolerance_freezes_from_first_gap(self):
        tracker = StableIntervalTracker(StabilityConfig(window=2, tolerance_intervals=0.5))
        report = update(tracker, 10)
        self.assertIsNone(report["resolved_tolerance_steps"])
        report = update(tracker, 14, 4, 7)
        self.assertEqual(report["resolved_tolerance_steps"], 2)
        self.assertEqual(report["status"], "stable")
        report = update(tracker, 22, 4, 7)
        self.assertEqual(report["resolved_tolerance_steps"], 2)
        self.assertEqual(report["reason"], "cadence_gap")

    def test_no_reference_or_accuracy_input(self):
        self.assertEqual(list(inspect.signature(StableIntervalTracker.update).parameters),
                         ["self", "step", "kk_fit", "qk_fit", "kk_available", "qk_available"])
        tracker = StableIntervalTracker()
        with self.assertRaises(TypeError):
            tracker.update(10, fit(10, 2), fit(10, 5), grokking_time=4)
        with self.assertRaises(TypeError):
            tracker.update(10, fit(10, 2), fit(10, 5), test_accuracy=1)


if __name__ == "__main__":
    unittest.main()
