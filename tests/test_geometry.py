"""Bounded CPU checks for task-independent coordinate and key-pair helpers."""

import itertools
import unittest

import numpy as np

from grokking_etoc.geometry import lift_qk, make_key_pairs, same_step_kk_pairs
from grokking_etoc.observables import coherent_gram, same_step_kk


class CoordinateLiftTests(unittest.TestCase):
    def test_odd_dimensions_and_heads_preserve_inner_products_and_distances(self):
        rng = np.random.default_rng(730)
        for heads, dimension in itertools.product((3, 5), (1, 3, 5)):
            with self.subTest(heads=heads, dimension=dimension):
                # Dyadic inputs keep this geometry comparison exactly representable.
                q, k = [rng.integers(-16, 17, size=(2, heads, 3, dimension)) / 8 for _ in range(2)]
                ql, kl, metadata = lift_qk(q, k)
                self.assertEqual(metadata, {"original_dim": dimension, "lifted_dim": dimension + 1,
                                            "padded": True, "default_theta": float(np.sqrt(dimension))})
                for original, lifted in ((q, ql), (k, kl)):
                    np.testing.assert_array_equal(lifted[..., :-1], original)
                    np.testing.assert_array_equal(lifted[..., -1], 0)
                points = np.concatenate((q, k), axis=0).reshape(-1, dimension)
                lifted = np.concatenate((ql, kl), axis=0).reshape(-1, dimension + 1)
                np.testing.assert_array_equal(points @ points.T, lifted @ lifted.T)
                np.testing.assert_array_equal(np.sum((points[:, None] - points[None, :])**2, axis=-1),
                                              np.sum((lifted[:, None] - lifted[None, :])**2, axis=-1))
                theta = metadata["default_theta"]
                expected = np.exp(-np.sum((q - k)**2, axis=-1) / (2 * theta))
                actual = np.abs(coherent_gram(ql[..., None, :], kl[..., None, :], theta=theta)[..., 0, 0])**2
                # Coherent exponentiation/trigonometry follows a different
                # float64 operation order than the direct distance formula.
                np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)

    def test_even_dimensions_and_any_positive_head_count_are_unchanged(self):
        for heads in (1, 3, 5, 7):
            q, k = np.ones((2, heads, 3, 4)), np.zeros((2, heads, 3, 4))
            ql, kl, metadata = lift_qk(q, k, odd_dimension="error")
            self.assertIs(ql, q)
            self.assertIs(kl, k)
            self.assertEqual(metadata, {"original_dim": 4, "lifted_dim": 4,
                                        "padded": False, "default_theta": 2.})

    def test_padded_dimension_one_retains_original_default_scale(self):
        q, k = np.zeros((2, 3, 1, 1)), np.zeros((2, 3, 1, 1))
        k[1] = 1
        _, lifted, metadata = lift_qk(q, k)
        result = same_step_kk_pairs(lifted, [[[0, 0], [1, 0]]], theta=metadata["default_theta"])
        expected = 2 * np.exp(-.5) * (-np.expm1(-.5))
        self.assertEqual(result["value"], expected)
        self.assertNotEqual(result["value"], same_step_kk_pairs(lifted, [[[0, 0], [1, 0]]])["value"])

    def test_invalid_coordinate_arrays_and_policies_raise(self):
        good = np.zeros((2, 3, 2, 3))
        invalid = [np.zeros((2, 3, 3)), np.zeros((0, 3, 2, 3)), np.zeros((2, 0, 2, 3)),
                   np.zeros((2, 3, 0, 3)), np.zeros((2, 3, 2, 0)), good + np.nan,
                   good + np.inf, good.astype(complex)]
        for value in invalid:
            with self.subTest(shape=value.shape, dtype=value.dtype), self.assertRaises(ValueError):
                lift_qk(value, value)
        with self.assertRaisesRegex(ValueError, "equal"):
            lift_qk(good, np.zeros((2, 3, 1, 3)))
        with self.assertRaisesRegex(ValueError, "Odd"):
            lift_qk(good, good, odd_dimension="error")
        with self.assertRaisesRegex(ValueError, "odd_dimension"):
            lift_qk(good, good, odd_dimension="other")


class ExplicitKeyPairTests(unittest.TestCase):
    def test_explicit_pairs_match_formula_for_every_head_and_nonuniform_scale(self):
        rng = np.random.default_rng(820)
        for heads in (3, 5):
            keys = rng.normal(scale=.3, size=(4, heads, 3, 4))
            pairs = np.array([[[0, 0], [2, 1]], [[1, 2], [1, 0]], [[3, 2], [0, 1]]])
            modes = np.array([.7, 1.3])
            result = same_step_kk_pairs(keys, pairs, theta=modes, quantile=.73)
            expected = []
            for head in range(heads):
                for (p, t), (r, s) in pairs:
                    x = np.sum((keys[p, head, t] - keys[r, head, s])**2 / np.repeat(modes, 2)) / 2
                    value = 2 * np.exp(-x) * (-np.expm1(-x))
                    expected.extend((value, value))
            np.testing.assert_array_equal(result["pair_values"], expected)
            self.assertEqual(result["value"], np.quantile(expected, .73, method="linear"))
            self.assertEqual(result["pair_count"], 2 * len(pairs) * heads)
            self.assertEqual(result["endpoint_pair_count"], len(pairs))
            self.assertEqual(result["head_count"], heads)
            self.assertEqual(result["aggregation"], "ordered_pairs_linear_quantile")
            self.assertTrue(result["numeric_pass"])

    def test_legacy_equivalent_representative_pairs_preserve_ordered_quantile(self):
        tokens = np.array([[0, 0], [0, 1], [1, 1], [2, 0]])
        keys = np.zeros((4, 3, 2, 2))
        pairs = []
        for pos in range(2):
            _, representatives = np.unique(tokens[:, pos], return_index=True)
            pairs.extend([[(left, pos), (right, pos)] for left, right in itertools.combinations(representatives, 2)])
            for head in range(3):
                keys[:, head, pos, 0] = tokens[:, pos] * (.4 + head + .2 * pos)
        for quantile in (0., .1, .5, .73, .9, 1.):
            with self.subTest(quantile=quantile):
                legacy = same_step_kk(keys, tokens, theta=1, quantile=quantile)
                generic = same_step_kk_pairs(keys, pairs, theta=1, quantile=quantile)
                np.testing.assert_array_equal(np.sort(generic["pair_values"]), np.sort(legacy["pair_values"]))
                self.assertEqual(generic["value"], legacy["value"])
                self.assertEqual(generic["pair_count"], legacy["pair_count"])

    def test_linear_quantile_requires_explicit_ordered_duplication(self):
        keys = np.zeros((3, 1, 1, 2))
        keys[2, 0, 0, 0] = np.sqrt(2 * np.log(2))
        result = same_step_kk_pairs(keys, [[[0, 0], [1, 0]], [[0, 0], [2, 0]]], theta=1)
        self.assertEqual(result["value"], np.quantile(result["pair_values"], .9, method="linear"))
        self.assertNotEqual(result["value"], np.quantile(result["pair_values"][::2], .9, method="linear"))

    def test_continuous_context_dependent_keys_need_no_labels(self):
        keys = np.random.default_rng(29).normal(size=(3, 5, 2, 2))
        pairs = make_key_pairs(3, 2)
        result = same_step_kk_pairs(keys, pairs)
        self.assertTrue(result["numeric_pass"])
        self.assertEqual(result["pair_count"], 60)
        with self.assertRaisesRegex(ValueError, "unequal input key vectors"):
            same_step_kk(keys, [[0, 0], [0, 1], [1, 1]])

    def test_single_probe_can_use_explicit_within_sequence_pairs(self):
        keys = np.zeros((1, 3, 2, 2))
        keys[:, :, 1, 0] = 1
        result = same_step_kk_pairs(keys, [[[0, 0], [0, 1]]], theta=1)
        self.assertEqual(result["pair_count"], 6)
        self.assertGreater(result["value"], 0)

    def test_near_equal_zero_and_underflow_diagnostics(self):
        keys = np.zeros((4, 1, 1, 2))
        keys[2, 0, 0, 0] = 1e-12
        keys[3, 0, 0, 0] = 100
        pairs = [[[0, 0], [1, 0]], [[0, 0], [2, 0]], [[0, 0], [3, 0]]]
        result = same_step_kk_pairs(keys, pairs, theta=1)
        self.assertEqual(result["pair_values"][0], 0)
        self.assertGreater(result["pair_values"][2], 0)
        self.assertAlmostEqual(result["pair_values"][2] / 1e-24, 1.)
        self.assertEqual(result["pair_values"][4], 0)
        self.assertEqual(result["overlap_underflow_count"], 2)
        self.assertEqual(result["pair_min"], 0)
        self.assertEqual(result["pair_max"], result["pair_values"][2])

    def test_invalid_pairs_raise(self):
        keys = np.zeros((3, 3, 2, 2))
        invalid = [[], np.empty((0, 2, 2), dtype=int), [[0, 0], [1, 0]],
                   [[[0., 0.], [1., 0.]]], [[[False, False], [True, False]]],
                   [[[0, 0], [0, 0]]], [[[0, 0], [1, 0]], [[1, 0], [0, 0]]],
                   [[[0, 0], [1, 0]], [[0, 0], [1, 0]]], [[[-1, 0], [1, 0]]],
                   [[[0, 0], [3, 0]]], [[[0, 0], [1, 2]]], [[[0, 0], [1, -1]]]]
        for pairs in invalid:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                same_step_kk_pairs(keys, pairs)

    def test_invalid_arrays_quantiles_theta_and_overflow_raise(self):
        keys, pairs = np.zeros((2, 3, 1, 2)), [[[0, 0], [1, 0]]]
        for quantile in (-.1, 1.1, np.nan, np.inf, [0.9], .9 + 0j, True, "0.9"):
            with self.subTest(quantile=quantile), self.assertRaises(ValueError):
                same_step_kk_pairs(keys, pairs, quantile=quantile)
        for invalid in (keys + np.nan, keys + np.inf, keys.astype(complex),
                        np.zeros((2, 3, 1, 3)), np.zeros((2, 0, 1, 2)), np.zeros((2, 3, 2))):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                same_step_kk_pairs(invalid, pairs)
        for theta in (0., -1., np.inf, [1., 2.]):
            with self.subTest(theta=theta), self.assertRaises(ValueError):
                same_step_kk_pairs(keys, pairs, theta=theta)
        keys[0], keys[1] = 1e308, -1e308
        with self.assertRaises(FloatingPointError):
            same_step_kk_pairs(keys, pairs)


class PairSelectionTests(unittest.TestCase):
    def test_complete_small_pool_preserves_position_and_probe_order(self):
        actual = make_key_pairs(5, 3, positions=(2, 0))
        expected = [[(left, pos), (right, pos)] for pos in (2, 0)
                    for left, right in itertools.combinations(range(5), 2)]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.int64)
        self.assertEqual(actual.shape, (20, 2, 2))
        np.testing.assert_array_equal(make_key_pairs(2, 2), [[[0, 0], [1, 0]], [[0, 1], [1, 1]]])

    def test_capped_sample_is_unique_deterministic_and_within_candidates(self):
        first = make_key_pairs(40, 5, positions=(1, 3), max_pairs=29, seed=18)
        np.testing.assert_array_equal(first, make_key_pairs(40, 5, positions=(1, 3), max_pairs=29, seed=18))
        self.assertFalse(np.array_equal(first, make_key_pairs(40, 5, positions=(1, 3), max_pairs=29, seed=19)))
        self.assertEqual(first.shape, (29, 2, 2))
        self.assertEqual(len({tuple(pair.flat) for pair in first}), 29)
        self.assertTrue(np.all(first[:, 0, 0] < first[:, 1, 0]))
        self.assertTrue(np.all(first[..., 0] < 40))
        self.assertTrue(np.all(first[:, 0, 1] == first[:, 1, 1]))
        self.assertTrue(np.isin(first[..., 1], [1, 3]).all())

    def test_huge_candidate_population_only_materializes_the_cap(self):
        pairs = make_key_pairs(10**12, 10**6, max_pairs=17, seed=902)
        self.assertEqual(pairs.shape, (17, 2, 2))
        self.assertEqual(pairs.nbytes, 17 * 4 * 8)
        self.assertTrue(np.all(pairs[..., 0] < 10**12))
        self.assertTrue(np.all(pairs[..., 1] < 10**6))
        self.assertTrue(np.all(pairs[:, 0, 0] < pairs[:, 1, 0]))
        self.assertTrue(np.all(pairs[:, 0, 1] == pairs[:, 1, 1]))

    def test_invalid_selection_requests_raise(self):
        for probes, tokens in ((1, 2), (0, 2), (-1, 2), (2., 2), (True, 2), (2, 0), (2, 2.)):
            with self.subTest(probes=probes, tokens=tokens), self.assertRaises(ValueError):
                make_key_pairs(probes, tokens)
        for positions in ((), (0, 0), (-1,), (2,), (True,), (.5,)):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                make_key_pairs(3, 2, positions=positions)
        for cap in (0, -1, True, 2.5):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                make_key_pairs(3, 2, max_pairs=cap)
        for seed in (-1, True, 2.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                make_key_pairs(3, 2, seed=seed)


if __name__ == "__main__":
    unittest.main()
