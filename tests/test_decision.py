"""Synthetic checks for mechanism v2; no archived trajectories are read here."""
from dataclasses import FrozenInstanceError
import json
import unittest

import numpy as np

from grokking_etoc.change_points import ChangePoint, fit_change_point
from grokking_etoc.decision import DecisionConfig, OnlineDecisionRule


def fit(step, event=2, **changes):
    result = ChangePoint(observed_at=step, time=event, valid=True, gain=0.9,
                         direction=1, n_valid=30, n_left=15, n_right=15,
                         tie_count=1).to_dict()
    result.update(changes)
    return result


def replay(kk_values, qk_values=None, *, spacing=1, config=None):
    if qk_values is None:
        qk_values = [None] * len(kk_values)
    rule, reports = OnlineDecisionRule(config), []
    steps, k_history, q_history = [], [], []
    for i, (kk, qk) in enumerate(zip(kk_values, qk_values)):
        step = i * spacing
        steps.append(step)
        k_history.append(np.nan if kk is None else kk)
        q_history.append(np.nan if qk is None else qk)
        reports.append(rule.update(
            step, kk, qk, fit_change_point(steps, k_history).to_dict(),
            fit_change_point(steps, q_history).to_dict(),
        ))
    return rule, reports


def short_rule(**changes):
    settings = dict(baseline_records=2, rise_records=1, stable_records=3,
                    tolerance_steps=0, min_event_shift_steps=0)
    settings.update(changes)
    rule = OnlineDecisionRule(DecisionConfig(**settings))
    rule.update(0, 0.1, None, None, None)
    rule.update(1, 0.1, None, None, None)
    rule.update(2, 0.2, None, fit(2, 1, at_left_boundary=True), None)
    return rule


class ConfigTests(unittest.TestCase):
    def test_frozen_defaults(self):
        config = DecisionConfig()
        self.assertEqual(config, DecisionConfig(1, 3, 0.02, 3.0, 5, None, 0.1, 10, None))
        with self.assertRaises(FrozenInstanceError):
            config.min_rise = 0.01
        with self.assertRaises(TypeError):
            OnlineDecisionRule({"stable_records": 1})

    def test_invalid_record_counts(self):
        for name in ("baseline_records", "rise_records", "stable_records", "early_rise_records"):
            for value in (True, False, 0, -1, 1.5, float("nan"), None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    DecisionConfig(**{name: value})

    def test_invalid_real_settings(self):
        for name in ("min_rise", "noise_multiplier", "min_gain", "tolerance_steps", "min_event_shift_steps"):
            for value in (True, False, float("inf"), float("-inf"), float("nan"), "1", -1):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    DecisionConfig(**{name: value})
        with self.assertRaises(ValueError):
            DecisionConfig(min_rise=0)
        with self.assertRaises(ValueError):
            DecisionConfig(min_gain=1.01)
        with self.assertRaises(ValueError):
            DecisionConfig(rise_records=4, early_rise_records=3)
        self.assertEqual(DecisionConfig(tolerance_steps=0, noise_multiplier=0, min_gain=0).min_gain, 0)

    def test_numpy_settings_have_plain_json_values(self):
        config = DecisionConfig(baseline_records=np.int64(3), min_gain=np.float64(.2))
        json.dumps(OnlineDecisionRule(config).report(), allow_nan=False)


class OnlineDecisionTests(unittest.TestCase):
    def test_early_rise_then_downturn_uses_real_prefix_fits_and_later_issuance(self):
        _, reports = replay([.1] + [.2] * 14 + [.12] * 25, spacing=100)
        self.assertIsNone(reports[28]["forecast"]["first_alert"])
        report = reports[29]
        forecast = report["forecast"]
        self.assertEqual(forecast["baseline"]["ended_at"], 0)
        self.assertEqual(forecast["first_rise"], {"started_at": 100, "detected_at": 300})
        self.assertEqual(forecast["first_alert"], {"issued_at": 2900, "event_time": 1500})
        self.assertEqual(forecast["status"], "active")
        self.assertTrue(forecast["stable"])
        self.assertFalse(forecast["sustained_rise"])
        self.assertEqual(forecast["initial_change_time"], 1000)
        self.assertEqual(forecast["required_event_shift_steps"], 200)
        self.assertEqual(report["resolved_tolerance_steps"], 200)
        self.assertEqual(report["cadence_steps"], 100)
        self.assertLess(forecast["first_alert"]["event_time"], forecast["first_alert"]["issued_at"])

    def test_constant_and_small_rises_never_issue(self):
        for values in ([.1] * 45, [.1] + [.119] * 14 + [.11] * 30):
            _, reports = replay(values)
            self.assertTrue(all(r["forecast"]["first_alert"] is None for r in reports))
            self.assertFalse(reports[-1]["forecast"]["sustained_rise"])
        self.assertTrue(reports[-1]["forecast"]["fit_stable"])

    def test_median_mad_baseline_and_strict_rise_threshold(self):
        rule = OnlineDecisionRule(DecisionConfig(baseline_records=10, stable_records=1,
                                                tolerance_steps=0, min_event_shift_steps=0))
        for step, value in enumerate([0., .02] * 5):
            rule.update(step, value, None, fit(step, 8, at_left_boundary=True) if step == 9 else None, None)
        baseline = rule.report()["forecast"]["baseline"]
        self.assertAlmostEqual(baseline["value"], .01)
        self.assertAlmostEqual(baseline["mad"], .01)
        self.assertAlmostEqual(baseline["noise_scale"], .014826)
        self.assertAlmostEqual(baseline["rise_threshold"], .01 + 3 * .014826)
        for step in range(10, 14):
            rule.update(step, baseline["rise_threshold"], None, fit(step, 10), None)
        self.assertEqual(rule.report()["forecast"]["rise_count"], 0)
        for step in range(14, 17):
            rule.update(step, .06, None, fit(step, 10), None)
        self.assertEqual(rule.report()["forecast"]["first_alert"]["issued_at"], 16)
        self.assertEqual(rule.report()["forecast"]["baseline"], baseline)

    def test_missing_record_resets_unfinished_baseline(self):
        rule = OnlineDecisionRule(DecisionConfig(baseline_records=10))
        for step in range(5):
            rule.update(step, .1, None, None, None)
        rule.update(5, None, None, None, None)
        for step in range(6, 15):
            rule.update(step, .2, None, None, None)
        self.assertIsNone(rule.report()["forecast"]["baseline"])
        rule.update(15, .2, None, None, None)
        baseline = rule.report()["forecast"]["baseline"]
        self.assertEqual((baseline["started_at"], baseline["ended_at"]), (6, 15))

    def test_cadence_gap_resets_unfinished_baseline(self):
        rule = OnlineDecisionRule(DecisionConfig(baseline_records=3))
        for step in (0, 1, 3, 4):
            rule.update(step, .1, None, None, None)
        self.assertIsNone(rule.report()["forecast"]["baseline"])
        rule.update(5, .1, None, None, None)
        self.assertEqual(rule.report()["forecast"]["baseline"]["started_at"], 3)
        self.assertEqual(rule.report()["resolved_tolerance_steps"], 2)

    def test_boundary_warmup_is_rejected_before_alert(self):
        _, reports = replay([.1] + [.2] * 14 + [.12] * 20)
        self.assertIn("boundary", reports[24]["forecast"]["fit_rejection"])
        self.assertEqual(reports[24]["forecast"]["stable_fit_count"], 0)
        self.assertEqual(reports[25]["forecast"]["stable_fit_count"], 1)
        # A step exactly after the minimum left segment is boundary-limited forever.
        _, boundary_reports = replay([.1] * 10 + [.2] * 30)
        self.assertIsNone(boundary_reports[-1]["forecast"]["first_alert"])
        self.assertIn("boundary", boundary_reports[-1]["forecast"]["fit_rejection"])

    def test_invalid_fit_gates_reset_kk_stability(self):
        cases = [
            {"valid": False}, {"at_left_boundary": True}, {"at_right_boundary": True},
            {"tie_count": 2}, {"tie_count": True}, {"gain": .0999}, {"gain": float("nan")},
            {"direction": 0}, {"direction": True}, {"observed_at": 3},
            {"time": 1}, {"time": 10}, {"time": True},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                rule = short_rule()
                rule.update(3, .2, None, fit(3), None)
                rule.update(4, .2, None, fit(4, **changes), None)
                forecast = rule.report()["forecast"]
                self.assertFalse(forecast["eligible_fit"])
                self.assertEqual(forecast["stable_fit_count"], 0)
                self.assertIsNone(forecast["first_alert"])

    def test_gain_threshold_is_inclusive(self):
        rule = short_rule(stable_records=1)
        rule.update(3, .2, None, fit(3, gain=.1), None)
        self.assertIsNotNone(rule.report()["forecast"]["first_alert"])

    def test_moving_estimates_do_not_appear_stable(self):
        rule = short_rule()
        for step, event in ((3, 2), (4, 3), (5, 4), (6, 4)):
            rule.update(step, .2, None, fit(step, event), None)
            self.assertIsNone(rule.report()["forecast"]["first_alert"])
        rule.update(7, .2, None, fit(7, 4), None)
        self.assertEqual(rule.report()["forecast"]["first_alert"], {"issued_at": 7, "event_time": 4})

    def test_tolerance_is_total_window_span_and_uses_current_estimate(self):
        rule = short_rule(tolerance_steps=2)
        for step, event in ((3, 2), (4, 3), (5, 4)):
            rule.update(step, .2, None, fit(step, event), None)
        forecast = rule.report()["forecast"]
        self.assertTrue(forecast["stable"])
        self.assertEqual(forecast["first_alert"], {"issued_at": 5, "event_time": 4})
        self.assertEqual(forecast["stability_span_steps"], 2)

    def test_missing_measurement_cannot_reuse_valid_fit_persistence(self):
        rule = short_rule(rise_records=2)
        for step in (3, 4):
            rule.update(step, .2, .2, fit(step), fit(step))
        rule.update(5, None, None, fit(5), fit(5))
        report = rule.report()
        self.assertEqual(report["forecast"]["rise_count"], 0)
        self.assertEqual(report["forecast"]["stable_fit_count"], 0)
        self.assertEqual(report["response"]["stable_fit_count"], 0)
        for step in (6, 7):
            rule.update(step, .2, .2, fit(step), fit(step))
            self.assertIsNone(rule.report()["forecast"]["first_alert"])
            self.assertFalse(rule.report()["response"]["stable"])
        rule.update(8, .2, .2, fit(8), fit(8))
        self.assertEqual(rule.report()["forecast"]["first_alert"]["issued_at"], 8)
        self.assertEqual(rule.report()["response"]["confirmed_at"], 8)

    def test_cadence_gap_resets_both_streams_even_with_explicit_tolerance(self):
        for tolerance in (None, 100):
            with self.subTest(tolerance=tolerance):
                rule = short_rule(rise_records=2, tolerance_steps=tolerance)
                for step in (3, 4, 6, 7):
                    rule.update(step, .2, .2, fit(step), fit(step))
                    self.assertIsNone(rule.report()["forecast"]["first_alert"])
                    self.assertFalse(rule.report()["response"]["stable"])
                rule.update(8, .2, .2, fit(8), fit(8))
                report = rule.report()
                self.assertEqual(report["forecast"]["first_alert"]["issued_at"], 8)
                self.assertEqual(report["response"]["confirmed_at"], 8)
                self.assertEqual(report["resolved_tolerance_steps"], 2 if tolerance is None else tolerance)

    def test_each_subsequent_cadence_mismatch_restarts_persistence(self):
        rule = short_rule(tolerance_steps=100)
        for step in (4, 6, 8, 10, 12):
            rule.update(step, .2, .2, fit(step), fit(step))
        self.assertEqual(rule.report()["forecast"]["stable_fit_count"], 1)
        self.assertIsNone(rule.report()["forecast"]["first_alert"])
        self.assertFalse(rule.report()["response"]["stable"])

    def test_first_alert_survives_unstable_revised_and_lost_states(self):
        rule = short_rule()
        for step in (3, 4, 5):
            rule.update(step, .2, None, fit(step), None)
        original = rule.report()["forecast"]["first_alert"]
        rule.update(6, .2, None, fit(6, 3), None)
        self.assertEqual(rule.report()["forecast"]["status"], "unstable")
        for step in (7, 8):
            rule.update(step, .2, None, fit(step, 3), None)
        self.assertEqual(rule.report()["forecast"]["status"], "revised")
        rule.update(9, .1, None, fit(9, 3), None)
        self.assertEqual(rule.report()["forecast"]["status"], "revised")
        self.assertTrue(rule.report()["forecast"]["stable"])
        self.assertEqual(rule.report()["forecast"]["first_alert"], original)
        rule.update(10, None, None, fit(10, 3), None)
        self.assertEqual(rule.report()["forecast"]["status"], "lost")
        self.assertFalse(rule.report()["forecast"]["stable"])
        self.assertEqual(rule.report()["forecast"]["first_alert"], original)

    def test_early_rise_remains_valid_after_current_kk_decline(self):
        rule = short_rule(rise_records=2)
        rule.update(3, .2, None, None, None)
        first_rise = rule.report()["forecast"]["first_rise"]
        for step in (4, 5, 6):
            rule.update(step, .1, None, fit(step), None)
        self.assertTrue(rule.report()["forecast"]["fit_stable"])
        self.assertEqual(rule.report()["forecast"]["first_alert"]["issued_at"], 6)
        self.assertFalse(rule.report()["forecast"]["sustained_rise"])
        self.assertEqual(rule.report()["forecast"]["first_rise"], first_rise)

    def test_rise_after_early_observation_window_cannot_issue(self):
        rule = OnlineDecisionRule(DecisionConfig(stable_records=3, tolerance_steps=0,
                                                min_event_shift_steps=0))
        for step in range(11):
            rule.update(step, .1, None, None, None)
        rule.update(11, .2, None, fit(11, 1, at_left_boundary=True), None)
        for step in (12, 13, 14):
            rule.update(step, .2, None, fit(step, 2), None)
        forecast = rule.report()["forecast"]
        self.assertTrue(forecast["fit_stable"])
        self.assertTrue(forecast["sustained_rise"])
        self.assertTrue(forecast["early_rise_window_closed"])
        self.assertEqual(forecast["early_rise_observations_elapsed"], 14)
        self.assertIsNone(forecast["first_rise"])
        self.assertIsNone(forecast["first_alert"])

    def test_early_rise_must_finish_within_window_inclusive_endpoint(self):
        for start, detected in ((8, 10), (9, None)):
            with self.subTest(start=start):
                rule = OnlineDecisionRule()
                for step in range(12):
                    rule.update(step, .2 if step >= start else .1, None, None, None)
                rise = rule.report()["forecast"]["first_rise"]
                self.assertEqual(None if rise is None else rise["detected_at"], detected)

    def test_early_rise_with_fixed_boundary_never_issues(self):
        _, reports = replay([.1] + [.49] * 39, spacing=100)
        forecast = reports[-1]["forecast"]
        self.assertIsNotNone(forecast["first_rise"])
        self.assertIsNone(forecast["first_alert"])
        self.assertEqual(forecast["initial_change_time"], 1000)
        self.assertIn("boundary", forecast["fit_rejection"])

    def test_marginal_change_movement_is_not_progression(self):
        rule = OnlineDecisionRule(DecisionConfig(tolerance_steps=0))
        for step in range(0, 1900, 100):
            rule.update(step, .1 if step == 0 else .4, None, None, None)
        rule.update(1900, .4, None, fit(1900, 1000, at_left_boundary=True, gain=.01), None)
        for step in range(2000, 3100, 100):
            rule.update(step, .3, None, fit(step, 1100, direction=-1), None)
        forecast = rule.report()["forecast"]
        self.assertEqual(forecast["initial_change_time"], 1000)
        self.assertEqual(forecast["required_event_shift_steps"], 200)
        self.assertIsNone(forecast["first_alert"])
        self.assertFalse(forecast["eligible_fit"])
        self.assertIn("progressed", forecast["fit_rejection"])

    def test_initial_boundary_low_gain_anchor_is_frozen_and_shift_is_strict(self):
        rule = short_rule(min_event_shift_steps=1)
        self.assertEqual(rule.report()["forecast"]["initial_change_time"], 1)
        rule.update(3, .2, None, fit(3, 2), None)
        self.assertFalse(rule.report()["forecast"]["eligible_fit"])
        for step in (4, 5, 6):
            rule.update(step, .15, None, fit(step, 3, direction=-1), None)
        forecast = rule.report()["forecast"]
        self.assertEqual(forecast["initial_change_time"], 1)
        self.assertEqual(forecast["first_alert"], {"issued_at": 6, "event_time": 3})

    def test_extreme_finite_baseline_arithmetic_never_emits_nonfinite_json(self):
        rule = OnlineDecisionRule(DecisionConfig(baseline_records=2, noise_multiplier=1e308))
        rule.update(0, -1e308, None, None, None)
        rule.update(1, 1e308, None, None, None)
        rule.update(2, .2, None, fit(2), None)
        report = rule.report()
        self.assertFalse(report["forecast"]["baseline"]["numeric_pass"])
        self.assertIsNone(report["forecast"]["first_alert"])
        json.dumps(report, allow_nan=False)

    def test_qk_trajectories_cannot_change_any_forecast_field(self):
        kk = [.1] + [.2] * 14 + [.12] * 25
        trajectories = ([None] * 40, [.1] * 40, [.2] * 15 + [.1] * 25,
                        [.1] * 20 + [.2] * 20, [.1, .3] * 20)
        expected = None
        for qk in trajectories:
            _, reports = replay(kk, qk)
            forecasts = [report["forecast"] for report in reports]
            if expected is None:
                expected = forecasts
            self.assertEqual(forecasts, expected)

    def test_qk_response_does_not_require_kk_and_accepts_negative_direction(self):
        _, reports = replay([None] * 40, [.2] * 15 + [.1] * 25)
        self.assertFalse(reports[28]["response"]["stable"])
        response = reports[29]["response"]
        self.assertTrue(response["stable"])
        self.assertEqual((response["change_time"], response["confirmed_at"]), (15, 29))
        self.assertIsNone(reports[29]["forecast"]["first_alert"])
        self.assertEqual(reports[29]["forecast"]["status"], "warmup")

    def test_qk_applies_gain_boundary_and_uniqueness_gates(self):
        for changes in ({"gain": .09}, {"at_left_boundary": True},
                        {"at_right_boundary": True}, {"tie_count": 2}, {"valid": False}):
            with self.subTest(changes=changes):
                rule = short_rule(stable_records=1)
                rule.update(3, None, .2, None, fit(3, direction=-1, **changes))
                self.assertFalse(rule.report()["response"]["stable"])
                self.assertIsNone(rule.report()["response"]["confirmed_at"])

    def test_response_first_confirmation_retained_when_current_confirmation_changes(self):
        rule = short_rule()
        for step in (3, 4, 5):
            rule.update(step, None, .2, None, fit(step, direction=-1))
        original = rule.report()["response"]["first_confirmation"]
        rule.update(6, None, None, None, fit(6))
        self.assertIsNone(rule.report()["response"]["confirmed_at"])
        self.assertEqual(rule.report()["response"]["status"], "lost")
        for step in (7, 8, 9):
            rule.update(step, None, .2, None, fit(step, 3))
        response = rule.report()["response"]
        self.assertEqual(response["first_confirmation"], original)
        self.assertEqual((response["change_time"], response["confirmed_at"]), (3, 9))

    def test_report_is_idempotent_detached_and_strict_json(self):
        rule, _ = replay([.1] + [.2] * 14 + [.12] * 25)
        expected = rule.report()
        for _ in range(7):
            self.assertEqual(rule.report(), expected)
        actual = rule.report()
        actual["forecast"]["first_alert"]["issued_at"] = -1
        actual["forecast"]["baseline"]["value"] = -1
        actual["config"]["min_rise"] = -1
        self.assertEqual(rule.report(), expected)
        self.assertEqual(json.loads(json.dumps(expected, allow_nan=False)), expected)
        json.dumps(OnlineDecisionRule().report(), allow_nan=False)

    def test_invalid_update_is_atomic(self):
        rule = short_rule()
        expected = rule.report()
        cases = [
            (2, .2, None, None, None), (1, .2, None, None, None),
            (True, .2, None, None, None), (-1, .2, None, None, None),
            (3.1, .2, None, None, None),
            (3, float("nan"), None, None, None), (3, .2, float("inf"), None, None),
            (3, True, None, None, None), (3, .2, False, None, None),
            (3, "0.2", None, None, None), (3, .2, None, [], None),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                rule.update(*args)
            self.assertEqual(rule.report(), expected)
        rule.update(np.int64(3), np.float64(.2), None, fit(3), None)
        self.assertEqual(rule.report()["observed_at"], 3)


if __name__ == "__main__":
    unittest.main()
