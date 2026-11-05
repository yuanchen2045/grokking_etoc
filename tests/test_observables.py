"""Bounded CPU checks; run with python -m unittest discover -s tests."""

import math
import unittest

import numpy as np

from grokking_etoc.observables import (
    coherent_gram,
    projector_commutator,
    same_step_kk,
    temporal_qk,
)


class ObservableTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4400104)

    def test_coherent_overlap_retains_phase_and_unit_diagonal(self):
        points = np.array([[.7, -.2, .1, .4], [.1, .3, -.5, .8]])
        modes = np.array([1.3, .9])
        gram = coherent_gram(points, theta=modes)
        delta = points[1] - points[0]
        distance = np.sum(delta**2 / np.repeat(modes, 2)) / 4
        phase = np.sum((points[0, ::2] * points[1, 1::2]
                        - points[0, 1::2] * points[1, ::2]) / modes) / 2
        self.assertAlmostEqual(gram[0, 1], np.exp(-distance + 1j * phase), places=14)
        np.testing.assert_array_equal(np.diag(gram), np.ones(2))
        np.testing.assert_array_equal(gram, gram.conj().T)
        self.assertNotEqual(gram[0, 1].imag, 0)

    def test_signed_gram_algebra_matches_explicit_hilbert_operators(self):
        states = self.rng.normal(size=(5, 12)) + 1j * self.rng.normal(size=(5, 12))
        states /= np.linalg.norm(states, axis=0)
        gram = states.conj().T @ states
        a = np.r_[np.ones(3), -np.ones(3), np.zeros(6)] / 300
        b = np.r_[np.zeros(6), np.ones(3), -np.ones(3)] / 300
        A, B = (states * a) @ states.conj().T, (states * b) @ states.conj().T
        C = A @ B - B @ A
        numerator = np.vdot(C, C).real
        p, r = np.vdot(A, A).real, np.vdot(B, B).real
        result = projector_commutator(gram, a, b)
        self.assertTrue(result["denominator_resolved"])
        self.assertAlmostEqual(float(result["value"]), numerator / (2 * p * r), places=14)
        np.testing.assert_allclose([result["numerator"], result["trace_a2"], result["trace_b2"]],
                                   [numerator, p, r], rtol=1e-13, atol=0)

    def test_batch_algebra_and_phase_sensitivity(self):
        points = self.rng.normal(scale=.8, size=(2, 12, 4))
        gram = coherent_gram(points)
        a = np.r_[np.ones(3), -np.ones(3), np.zeros(6)]
        b = np.r_[np.zeros(6), np.ones(3), -np.ones(3)]
        original = projector_commutator(gram, a, b)
        conjugated = projector_commutator(gram.conj(), a, b)
        phase_removed = projector_commutator(np.abs(gram), a, b)
        np.testing.assert_allclose(original["value"], conjugated["value"], atol=1e-14)
        self.assertGreater(float(np.max(np.abs(original["value"] - phase_removed["value"]))), 1e-5)

    @staticmethod
    def _single_mode_states(points, theta, cutoff=32):
        # Independent test-only oscillator coefficients. Small amplitudes make
        # the omitted tail negligible; production never uses a Fock cutoff.
        alpha = (points[:, 0] + 1j * points[:, 1]) / math.sqrt(2 * theta)
        return np.array([np.exp(-abs(alpha)**2 / 2) * alpha**n / math.sqrt(math.factorial(n))
                         for n in range(cutoff)])

    def test_temporal_mixture_and_mean_against_independent_states(self):
        q, k, pq, pk = [self.rng.normal(scale=.4, size=(2, 2, 3, 2)) for _ in range(4)]
        result = temporal_qk(q, k, pq, pk, precision="float64")
        expected = np.empty((2, 2))
        for index in np.ndindex(2, 2):
            states = [self._single_mode_states(x[index], np.sqrt(2)) for x in (q, k, pq, pk)]
            AQ, AK, PQ, PK = [s @ s.conj().T / 3 for s in states]
            A, B = (AQ - PQ) / 100, (AK - PK) / 100
            C = A @ B - B @ A
            expected[index] = np.vdot(C, C).real / (2 * np.vdot(A, A).real * np.vdot(B, B).real)
        np.testing.assert_allclose(result["locals"]["value"], expected, rtol=1e-11, atol=1e-13)
        self.assertAlmostEqual(result["value"], float(expected.mean()), places=12)
        self.assertEqual(result["query_positions"], (0, 1, 2))
        self.assertEqual(result["key_positions"], (0, 1, 2))
        self.assertTrue(result["numeric_pass"])

    def test_lag_cancels_in_ratio_but_preserves_physical_scaling(self):
        args = [self.rng.normal(size=(1, 1, 3, 4)) for _ in range(4)]
        first = temporal_qk(*args, lag=100, precision="float64")
        second = temporal_qk(*args, lag=500, precision="float64")
        self.assertAlmostEqual(first["value"], second["value"], places=14)
        np.testing.assert_allclose(first["locals"]["numerator"], second["locals"]["numerator"] * 5**4)
        np.testing.assert_allclose(first["locals"]["trace_a2"], second["locals"]["trace_a2"] * 5**2)

    def test_unchanged_increment_is_undefined_not_zero(self):
        q, k, pk = [self.rng.normal(size=(1, 1, 3, 4)) for _ in range(3)]
        result = temporal_qk(q, k, q.copy(), pk)
        self.assertTrue(np.isnan(result["value"]))
        self.assertFalse(result["numeric_pass"])
        self.assertFalse(result["denominator_resolved"])
        self.assertEqual(float(result["locals"]["numerator"].item()), 0)
        self.assertEqual(result["precision_repaired_count"], 0)

    def test_high_precision_recovers_near_unchanged_denominators(self):
        q, k = [self.rng.normal(scale=.4, size=(1, 1, 3, 4)) for _ in range(2)]
        pq = q + self.rng.normal(scale=1e-6, size=q.shape)
        pk = k + self.rng.normal(scale=1e-6, size=k.shape)
        initial = temporal_qk(q, k, pq, pk, precision="float64")
        recovered = temporal_qk(q, k, pq, pk)
        self.assertFalse(initial["numeric_pass"])
        self.assertTrue(recovered["numeric_pass"])
        self.assertEqual(recovered["precision_repaired_count"], 1)
        self.assertEqual(recovered["locals"]["precision"].item(), "mpmath50/80")
        self.assertGreater(recovered["value"], 0)
        self.assertLessEqual(recovered["value"], 1)

    def test_forced_precision_matches_float64_on_resolved_record(self):
        args = [self.rng.normal(scale=.4, size=(1, 1, 3, 4)) for _ in range(4)]
        initial = temporal_qk(*args, precision="float64")
        high = temporal_qk(*args, precision="mpmath")
        self.assertLessEqual(abs(initial["value"] - high["value"]), initial["error_estimate"])
        self.assertAlmostEqual(initial["value"], high["value"], places=12)

    def test_explicit_token_subsets_are_not_implicitly_applied(self):
        args = [self.rng.normal(size=(1, 1, 3, 4)) for _ in range(4)]
        all_tokens = temporal_qk(*args, precision="float64")
        selected = temporal_qk(*args, query_positions=(2,), key_positions=(0, 1), precision="mpmath")
        self.assertEqual(selected["query_positions"], (2,))
        self.assertEqual(selected["key_positions"], (0, 1))
        self.assertGreater(abs(all_tokens["value"] - selected["value"]), 1e-5)

    def test_kk_matches_explicit_two_state_commutator(self):
        for scaled_distance in [0., 1e-12, .01, .3, np.log(2), 2., 20.]:
            keys = np.zeros((2, 1, 1, 2))
            keys[1, 0, 0, 0] = np.sqrt(2 * scaled_distance)
            result = same_step_kk(keys, [[0], [1]], positions=(0,), theta=1)
            overlap = np.exp(-scaled_distance)
            left = np.array([1, 0], complex)
            right = np.array([np.sqrt(overlap) * np.exp(.37j), np.sqrt(-np.expm1(-scaled_distance))])
            A, B = np.outer(left, left.conj()), np.outer(right, right.conj())
            C = A @ B - B @ A
            self.assertAlmostEqual(result["value"], np.vdot(C, C).real, places=14)
            self.assertEqual(result["pair_count"], 2)

    def test_kk_pooling_deduplicates_labels_and_uses_ordered_pairs(self):
        tokens = np.array([[0, 0], [0, 1], [1, 1], [2, 0]])
        keys = np.zeros((4, 2, 2, 2))
        for head in range(2):
            for pos in range(2):
                keys[:, head, pos, 0] = tokens[:, pos] * (.4 + head + .2 * pos)
        result = same_step_kk(keys, tokens, theta=1)
        expected = []
        for pos in range(2):
            for head in range(2):
                labels = np.unique(tokens[:, pos])
                for left in labels:
                    for right in labels:
                        if left != right:
                            x = ((left - right) * (.4 + head + .2 * pos))**2 / 2
                            expected.append(2 * np.exp(-x) * (-np.expm1(-x)))
        np.testing.assert_allclose(result["pair_values"], expected, rtol=1e-14)
        self.assertEqual(result["unique_counts"], (3, 2))
        self.assertEqual(result["pair_count"], 16)
        self.assertAlmostEqual(result["value"], np.quantile(expected, .9, method="linear"), places=14)

    def test_kk_rejects_context_dependent_duplicate_keys(self):
        keys = np.zeros((3, 1, 2, 2))
        keys[1, 0, 0, 0] = 1e-15
        with self.assertRaisesRegex(ValueError, "unequal input key vectors"):
            same_step_kk(keys, [[0, 0], [0, 1], [1, 1]])

    def test_rejects_invalid_inputs_and_non_psd_gram(self):
        with self.assertRaisesRegex(ValueError, "even dimension"):
            coherent_gram(np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "finite"):
            coherent_gram([[np.nan, 0]])
        with self.assertRaisesRegex(ValueError, "positive"):
            coherent_gram([[0, 0]], theta=0)
        with self.assertRaisesRegex(ValueError, "negative Gram"):
            projector_commutator([[1, 2], [2, 1]], [1, 0], [0, 1])
        with self.assertRaisesRegex(ValueError, "two unique"):
            same_step_kk(np.zeros((2, 1, 2, 2)), [[0, 0], [0, 0]])


if __name__ == "__main__":
    unittest.main()
