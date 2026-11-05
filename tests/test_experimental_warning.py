"""Public experimental interface and isolation from localization defaults."""
import json
import unittest
from grokking_etoc import SignalMonitor, StabilityConfig
from grokking_etoc.experimental import BurnInKKWarning, OnlineKKWarning, WarningConfig


class ExperimentalWarningTests(unittest.TestCase):
    def test_explicit_streaming_config_and_forecast_window(self):
        detector = OnlineKKWarning(WarningConfig(family='mean_shift', width=5, threshold=.05))
        values = [.1]*5 + [.2]*6
        for i, kk in enumerate(values):
            result = detector.update(i*100, kk)
        warning = result['warning']
        self.assertEqual(warning['issued_at'], 1000)
        self.assertEqual(warning['expires_at'], 3000)
        self.assertEqual(warning['direction'], 'increase')
        json.dumps(result, allow_nan=False)

    def test_warning_history_is_separate_from_localization(self):
        self.assertEqual(StabilityConfig().window, 20)
        self.assertFalse(SignalMonitor().enable_prediction)
        with self.assertRaises(TypeError):
            OnlineKKWarning()
        detector = OnlineKKWarning(WarningConfig())
        for i in range(11): detector.update(i*100, .1+.01*i)
        original = detector.report()['warning']
        detector.update(1100, None)
        self.assertEqual(detector.report()['warning'], original)
        self.assertFalse(SignalMonitor().enable_prediction)

    def test_zero_burnin_reproduces_base_detector(self):
        for family in ('slope', 'mean_shift', 'ewma_gap', 'slope_peak'):
            cfg = WarningConfig(family=family)
            base = OnlineKKWarning(cfg)
            wrapped = BurnInKKWarning(cfg, burn_in_intervals=0)
            for i, value in enumerate([.1]*10 + [.1+.02*j for j in range(10)] + [None, .2, .3]):
                expected = base.update(i*100, value)
                actual = wrapped.update(i*100, value)
                self.assertEqual({k:actual[k] for k in expected}, expected)

    def test_discarded_values_do_not_affect_retained_segment(self):
        cfg = WarningConfig(family='mean_shift', width=5, threshold=.05)
        left = BurnInKKWarning(cfg, burn_in_intervals=10)
        right = BurnInKKWarning(cfg, burn_in_intervals=10)
        for i in range(10):
            self.assertIsNone(left.update(i*100, .49)['warning'])
            self.assertIsNone(right.update(i*100, None)['warning'])
        for i, value in enumerate([.1]*5 + [.2]*6, 10):
            a = left.update(i*100, value)
            b = right.update(i*100, value)
            self.assertEqual(a, b)
            if i < 20: self.assertIsNone(a['warning'])
        self.assertEqual(a['warning']['issued_at'], 2000)
        self.assertEqual(a['retained_start'], 1000)
        self.assertEqual(a['burn_in_until'], 1000)

    def test_invalid_discarded_input_does_not_mutate_state(self):
        detector = BurnInKKWarning(WarningConfig(), burn_in_intervals=10)
        detector.update(500, .1)
        before = detector.report()
        for step, value in [(500, .1), (600, float('inf')), (600, True), (600.5, .1)]:
            with self.assertRaises(ValueError): detector.update(step, value)
            self.assertEqual(detector.report(), before)
        result = detector.update(600, .2)
        self.assertEqual(result['burn_in_until'], 1500)
        with self.assertRaises(ValueError): BurnInKKWarning(WarningConfig(), burn_in_intervals=-1)

    def test_cadence_and_gaps_survive_cutoff(self):
        detector = BurnInKKWarning(WarningConfig(), burn_in_intervals=2)
        for step in [0, 100, 300, 500]: result = detector.update(step, .1)
        self.assertEqual(result['cadence_steps'], 100)
        self.assertEqual(result['retained_start'], 300)
        self.assertEqual(detector.detector.segment_count, 1)


if __name__ == '__main__':
    unittest.main()
