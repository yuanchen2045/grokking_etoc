import unittest
import numpy as np
from grokking_etoc import fit_change_point, SignalMonitor, sustained_accuracy_time


class ChangePointTests(unittest.TestCase):
    def test_known_step_both_directions(self):
        t = np.arange(101)*100
        for sign in [-1, 1]:
            r = fit_change_point(t, sign*np.r_[np.zeros(37), np.ones(64)])
            self.assertEqual((r.time, r.direction), (3700, sign))
            self.assertEqual(r.observed_at, 10000)

    def test_against_direct_residual_enumeration(self):
        rng = np.random.default_rng(3)
        for n in [20, 37, 101]:
            y = rng.normal(size=n)
            direct = [np.sum((y[:i]-y[:i].mean())**2)+np.sum((y[i:]-y[i:].mean())**2)
                      for i in range(10, n-9)]
            expected = 10+int(np.argmin(direct))
            self.assertEqual(fit_change_point(np.arange(n)*7, y).time, expected*7)

    def test_no_future_dependence(self):
        t = np.arange(100)*100
        y = np.r_[np.zeros(30), np.ones(70)]
        original = fit_change_point(t, y, observed_at=6000)
        y[61:] = np.arange(39)**3
        self.assertEqual(original, fit_change_point(t, y, observed_at=6000))

    def test_constant_missing_tie_boundary_and_tiny_scale(self):
        t = np.arange(101)*100
        self.assertFalse(fit_change_point(t, np.ones(101)).valid)
        self.assertFalse(fit_change_point(t, np.full(101, np.nan)).valid)
        ramp = fit_change_point(t, t.astype(float))
        self.assertEqual((ramp.time, ramp.tie_count), (5000, 2))
        r = fit_change_point(t, 1e-200*np.r_[np.zeros(91), np.ones(10)])
        self.assertEqual(r.time, 9100)
        self.assertTrue(r.at_right_boundary)

    def test_bad_order(self):
        with self.assertRaises(ValueError):
            fit_change_point([0, 100, 100], [0, 1, 2])

    def test_monitor_and_distinct_observation_time(self):
        m = SignalMonitor()
        for i in range(50):
            r = m.observe_signals(i*100, kk=float(i >= 15), qk=float(i >= 30))
        self.assertEqual(r['candidate_interval'], [1500, 3000])
        self.assertEqual(r['observed_at'], 4900)
        with self.assertRaises(ValueError):
            m.observe_signals(4900, kk=1)

    def test_reference_needs_consecutive_observations(self):
        r = sustained_accuracy_time([0,100,200,300], [0,.95,.95,.95])
        self.assertEqual(r, {'time': 100, 'confirmed_at': 300})
        r = sustained_accuracy_time([0,100,300], [.95,.95,.95])
        self.assertIsNone(r['time'])


if __name__ == '__main__':
    unittest.main()
