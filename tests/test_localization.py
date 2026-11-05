import json
import unittest

import numpy as np

from grokking_etoc.change_points import fit_change_point
from grokking_etoc.localization import locate_grokking


class LocalizationTests(unittest.TestCase):
    def setUp(self):
        self.steps = np.arange(101) * 100
        self.kk = (self.steps >= 2000).astype(float)
        self.qk = (self.steps >= 7000).astype(float)

    def locate(self, **kwargs):
        return locate_grokking(self.steps, self.kk, self.qk, **kwargs)

    def test_ordered_interval_and_exact_schema(self):
        result = self.locate(grokking_time=5000)
        self.assertEqual(set(result), {
            "analysis", "horizon", "observed_at", "kk", "qk", "interval",
            "grokking_time", "inside_interval", "status", "reason", "reference",
            "comparison", "min_segment",
        })
        self.assertEqual(result["analysis"], "localization")
        self.assertEqual(result["comparison"], "kk.time < grokking_time < qk.time")
        self.assertEqual(result["interval"], [2000, 7000])
        self.assertEqual(result["grokking_time"], 5000)
        self.assertTrue(result["inside_interval"])
        self.assertEqual((result["status"], result["reason"]), ("inside", "inside_interval"))
        self.assertEqual((result["horizon"], result["observed_at"]), (10000, 10000))
        self.assertEqual(result["reference"], {
            "source": "provided", "time": 5000, "confirmed_at": None,
            "threshold": None, "count": None, "cadence": None,
        })
        for name, values in (("kk", self.kk), ("qk", self.qk)):
            self.assertEqual(result[name], fit_change_point(self.steps, values).to_dict())

    def test_strict_reference_bounds(self):
        for reference in (0, 2000, 7000, 9000):
            with self.subTest(reference=reference):
                result = self.locate(grokking_time=reference)
                self.assertIs(result["inside_interval"], False)
                self.assertEqual((result["status"], result["reason"]), ("outside", "outside_interval"))

    def test_reversed_and_equal_bounds_are_outside(self):
        for kk, qk in ((self.qk, self.kk), (self.kk, self.kk)):
            result = locate_grokking(self.steps, kk, qk, grokking_time=5000)
            self.assertIsNone(result["interval"])
            self.assertIs(result["inside_interval"], False)
            self.assertEqual((result["status"], result["reason"]), ("outside", "invalid_interval_order"))

    def test_missing_reference_retains_interval_but_is_unresolved(self):
        result = self.locate()
        self.assertEqual(result["interval"], [2000, 7000])
        self.assertIsNone(result["grokking_time"])
        self.assertIsNone(result["inside_interval"])
        self.assertEqual((result["status"], result["reason"]), ("unresolved", "missing_reference"))
        self.assertEqual(result["reference"]["source"], "missing")

    def test_missing_constant_or_insufficient_signal_is_unresolved(self):
        for signal in ([None] * 101, np.full(101, np.nan), np.zeros(101)):
            result = locate_grokking(self.steps, signal, self.qk, grokking_time=5000)
            self.assertIsNone(result["interval"])
            self.assertIsNone(result["inside_interval"])
            self.assertEqual(result["reason"], "unavailable_change_points")
        result = locate_grokking(np.arange(19), np.arange(19), np.arange(19), grokking_time=10)
        self.assertFalse(result["kk"]["valid"])
        self.assertEqual(result["status"], "unresolved")

    def test_missing_samples_use_original_fit(self):
        kk = self.kk.astype(object)
        qk = self.qk.copy()
        kk[::7] = None
        qk[::11] = np.nan
        result = locate_grokking(self.steps, kk, qk, grokking_time=5000)
        self.assertEqual(result["kk"], fit_change_point(self.steps, kk).to_dict())
        self.assertEqual(result["qk"], fit_change_point(self.steps, qk).to_dict())
        self.assertTrue(result["inside_interval"])

    def test_future_provided_reference_is_unresolved(self):
        result = self.locate(horizon=9000, grokking_time=9500)
        self.assertEqual(result["interval"], [2000, 7000])
        self.assertEqual(result["reference"]["time"], 9500)
        self.assertIsNone(result["grokking_time"])
        self.assertIsNone(result["inside_interval"])
        self.assertEqual((result["status"], result["reason"]), ("unresolved", "not_yet_observed"))

    def test_accuracy_reference_and_confirmation(self):
        accuracy = np.where(self.steps >= 5000, 0.95, 0.1)
        result = self.locate(test_accuracy=accuracy)
        self.assertEqual(result["reference"], {
            "source": "sustained_test_accuracy", "time": 5000, "confirmed_at": 5200,
            "threshold": 0.9, "count": 3, "cadence": 100,
        })
        self.assertEqual(result["grokking_time"], 5000)
        self.assertEqual(result["status"], "inside")
        for horizon in (5000, 5100, 5199):
            with self.subTest(horizon=horizon):
                prefix = self.locate(horizon=horizon, test_accuracy=accuracy)
                self.assertIsNone(prefix["grokking_time"])
                self.assertIsNone(prefix["reference"]["time"])
                self.assertIsNone(prefix["reference"]["confirmed_at"])
                self.assertEqual(prefix["reason"], "accuracy_not_confirmed")
        self.assertEqual(self.locate(horizon=5200, test_accuracy=accuracy)["grokking_time"], 5000)

    def test_independent_accuracy_steps_and_between_sample_horizon(self):
        result = self.locate(horizon=8950, test_accuracy=[0.95] * 3,
                             accuracy_steps=[8750, 8850, 8950])
        self.assertEqual((result["horizon"], result["observed_at"]), (8950, 8900))
        self.assertEqual(result["reference"]["confirmed_at"], 8950)
        self.assertEqual(result["grokking_time"], 8750)
        self.assertEqual(result["status"], "outside")
        self.assertEqual(result["kk"]["observed_at"], 8900)
        self.assertEqual(result["qk"]["observed_at"], 8900)

    def test_accuracy_rule_parameters_and_missing_cadence(self):
        result = self.locate(test_accuracy=[0.8, 0.8], accuracy_steps=[4000, 4250],
                             accuracy_threshold=0.8, accuracy_count=2, accuracy_cadence=250)
        self.assertEqual(result["grokking_time"], 4000)
        self.assertEqual(result["reference"]["confirmed_at"], 4250)
        result = self.locate(test_accuracy=[0.95] * 3, accuracy_steps=[4000, 4100, 4300])
        self.assertEqual(result["reason"], "accuracy_not_confirmed")

    def test_future_values_cannot_change_fits_or_reference(self):
        accuracy = np.where(self.steps >= 5000, 0.95, 0.1).astype(object)
        expected = self.locate(horizon=8500, test_accuracy=accuracy)
        kk, qk = self.kk.astype(object), self.qk.astype(object)
        kk[86:], qk[86:], accuracy[86:] = "future", np.inf, "future"
        actual = locate_grokking(self.steps, kk, qk, horizon=8500, test_accuracy=accuracy)
        self.assertEqual(actual, expected)

    def test_reference_does_not_select_fits(self):
        first = self.locate(grokking_time=1000)
        second = self.locate(grokking_time=5000)
        third = self.locate(test_accuracy=np.ones(101))
        for name in ("kk", "qk"):
            self.assertEqual(first[name], second[name])
            self.assertEqual(first[name], third[name])

    def test_observed_nonreal_values_are_rejected(self):
        for dtype in (complex, object):
            for name in ("kk", "qk", "test_accuracy"):
                with self.subTest(dtype=dtype, name=name):
                    values = {
                        "kk": self.kk.astype(dtype), "qk": self.qk.astype(dtype),
                        "test_accuracy": np.ones(101, dtype=dtype),
                    }
                    values[name][50] = 0.95 + 0.01j
                    originals = {key: value.copy() for key, value in values.items()}
                    with self.assertRaisesRegex(ValueError, f"observed {name} must be real"):
                        locate_grokking(self.steps, **values)
                    for key in values:
                        np.testing.assert_array_equal(values[key], originals[key])

    def test_future_complex_values_do_not_poison_real_prefix(self):
        accuracy = np.where(self.steps >= 5000, 0.95, 0.1)
        expected = self.locate(horizon=8500, test_accuracy=accuracy)
        for dtype in (complex, object):
            with self.subTest(dtype=dtype):
                kk, qk, acc = [array.astype(dtype) for array in (self.kk, self.qk, accuracy)]
                kk[86:], qk[86:], acc[86:] = 1 + 2j, 3 + 4j, 5 + 6j
                result = locate_grokking(self.steps, kk, qk, horizon=8500, test_accuracy=acc)
                self.assertEqual(result, expected)
                if dtype is complex:
                    self.assertEqual(locate_grokking(
                        self.steps[:86], kk[:86], qk[:86], test_accuracy=acc[:86]
                    ), expected)

    def test_small_gain_boundary_ties_and_direction_are_not_gates(self):
        low_gain = np.tile([-1.0, 1.0], 50)
        low_gain[30:] += 0.02
        result = locate_grokking(self.steps[:100], low_gain, self.qk[:100], grokking_time=5000)
        self.assertTrue(result["kk"]["valid"])
        self.assertLess(result["kk"]["gain"], 0.1)
        self.assertEqual(result["kk"], fit_change_point(self.steps[:100], low_gain).to_dict())
        kk = -(self.steps >= 1000).astype(float)
        qk = -(self.steps >= 9100).astype(float)
        result = locate_grokking(self.steps, kk, qk, grokking_time=5000)
        self.assertTrue(result["kk"]["at_left_boundary"])
        self.assertTrue(result["qk"]["at_right_boundary"])
        self.assertEqual((result["kk"]["direction"], result["qk"]["direction"]), (-1, -1))
        self.assertEqual(result["status"], "inside")
        result = locate_grokking(self.steps, self.steps.astype(float), self.qk, grokking_time=6000)
        self.assertEqual(result["kk"]["tie_count"], 2)
        self.assertEqual(result["status"], "inside")

    def test_empty_input_and_horizon_before_first_step(self):
        for kwargs in ({}, {"horizon": 10}, {"horizon": 10, "grokking_time": 20}):
            result = locate_grokking([], [], [], **kwargs)
            self.assertEqual(result["status"], "unresolved")
            self.assertIsNone(result["observed_at"])
            self.assertIsNone(result["inside_interval"])
        result = locate_grokking([100, 200], [0, 1], [0, 1], horizon=50, grokking_time=0)
        self.assertIsNone(result["observed_at"])
        self.assertEqual(result["reason"], "unavailable_change_points")

    def test_beyond_data_horizon_rejected(self):
        with self.assertRaisesRegex(ValueError, "horizon exceeds"):
            self.locate(horizon=10001)

    def test_ambiguous_reference_or_accuracy_steps_rejected(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.locate(grokking_time=5000, test_accuracy=np.ones(101))
        with self.assertRaisesRegex(ValueError, "accuracy_steps requires"):
            self.locate(accuracy_steps=[0])

    def test_integer_parameters_rejected_clearly(self):
        for key in ("horizon", "grokking_time", "min_segment"):
            for value in (-1, 1.5, True, np.bool_(True)):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        self.locate(**{key: value})

    def test_accuracy_validation_applies_to_observed_values(self):
        for accuracy in ([np.nan], [np.inf], [-0.1], [1.1], [None], ["bad"]):
            with self.subTest(accuracy=accuracy):
                with self.assertRaisesRegex(ValueError, "observed test_accuracy"):
                    self.locate(test_accuracy=accuracy, accuracy_steps=[5000])
        for steps in ([5000, 5000], [5000, 4000], [-1, 100], [0, 0.5]):
            with self.assertRaisesRegex(ValueError, "accuracy_steps"):
                self.locate(test_accuracy=[0.1, 0.2], accuracy_steps=steps)
        with self.assertRaisesRegex(ValueError, "equal length"):
            self.locate(test_accuracy=[0.95])
        for key, bad in (("accuracy_threshold", np.nan), ("accuracy_threshold", 1.1),
                         ("accuracy_threshold", "bad"), ("accuracy_count", 0),
                         ("accuracy_count", 1.5), ("accuracy_cadence", True)):
            with self.subTest(key=key, bad=bad):
                with self.assertRaisesRegex(ValueError, key):
                    self.locate(test_accuracy=np.ones(101), **{key: bad})

    def test_signal_alignment_and_infinity(self):
        with self.assertRaisesRegex(ValueError, "kk and steps"):
            locate_grokking(self.steps, [1], self.qk)
        with self.assertRaisesRegex(ValueError, "qk and steps"):
            locate_grokking(self.steps, self.kk, [[1] * 101])
        bad = self.kk.copy()
        bad[20] = np.inf
        with self.assertRaisesRegex(ValueError, "infinity"):
            locate_grokking(self.steps, bad, self.qk)

    def test_inputs_are_not_mutated_on_success_or_failure(self):
        arrays = [self.steps, self.kk, self.qk, np.ones(101)]
        copies = [value.copy() for value in arrays]
        locate_grokking(*arrays[:3], test_accuracy=arrays[3], horizon=8500)
        with self.assertRaises(ValueError):
            locate_grokking(*arrays[:3], test_accuracy=arrays[3], accuracy_count=0)
        for value, original in zip(arrays, copies):
            np.testing.assert_array_equal(value, original)

    def test_json_serialization_with_numpy_parameters(self):
        cases = [
            self.locate(horizon=np.int64(10000), grokking_time=np.int64(5000), min_segment=np.int64(10)),
            self.locate(test_accuracy=np.ones(101), accuracy_threshold=np.float64(0.9),
                        accuracy_count=np.int64(3), accuracy_cadence=np.int64(100)),
            locate_grokking([], [], []),
            locate_grokking(self.steps, [None] * 101, self.qk, grokking_time=5000),
        ]
        for result in cases:
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


if __name__ == "__main__":
    unittest.main()
