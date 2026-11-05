"""Facade parity, forecast lifecycle, and causal streaming contracts."""
from dataclasses import FrozenInstanceError, asdict
import json
import unittest

import numpy as np

from grokking_etoc.datasets import load_example
from grokking_etoc.experimental import BurnInKKWarning, WarningConfig
from grokking_etoc.prediction import OnlineGrokkingPredictor, PredictionConfig


class PredictionConfigTests(unittest.TestCase):
    def test_selected_defaults_and_frozen_configuration(self):
        config = PredictionConfig()
        self.assertEqual(asdict(config), dict(burn_in_intervals=10, width=5,
                         threshold=.05, warmup=10, persistence=2, horizon=20))
        with self.assertRaises(FrozenInstanceError):
            config.width = 2
        for value in ({}, WarningConfig(), False):
            with self.subTest(value=value), self.assertRaises(TypeError):
                OnlineGrokkingPredictor(value)

    def test_validation_reuses_backend_constraints(self):
        for name, invalid in {
            'burn_in_intervals': (-1, True, 1.0, None, '2'),
            'width': (0, 1, True, 2.0, None),
            'warmup': (0, 1, False, 2.0, None),
            'persistence': (0, -1, True, 1.0, None),
            'horizon': (0, -1, False, 2.0, None),
            'threshold': (0, -1, True, None, '1', float('nan'), float('inf')),
        }.items():
            for value in invalid:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    PredictionConfig(**{name: value})

    def test_numpy_configuration_and_observations_are_json_safe(self):
        config = PredictionConfig(np.int64(0), np.int64(2), np.float64(.05),
                                  np.int64(2), np.int64(1), np.int64(2))
        predictor = OnlineGrokkingPredictor(config)
        predictor.update(np.int64(0), np.float64(.1))
        result = predictor.update(np.int64(10), np.float64(.2))
        self.assertIs(type(config.width), int)
        self.assertIs(type(config.threshold), float)
        self.assertTrue(result['new_warning'])
        json.dumps(result, allow_nan=False)


class OnlinePredictionTests(unittest.TestCase):
    def test_default_matches_selected_backend_on_bundled_traces(self):
        for task in ('addition', 'multiplication', 'copy'):
            with self.subTest(task=task):
                data = load_example(task)
                predictor = OnlineGrokkingPredictor()
                backend = BurnInKKWarning(WarningConfig(family='slope', width=5,
                    threshold=.05, warmup=10, persistence=2, horizon=20),
                    burn_in_intervals=10)
                for step, kk in zip(data['step'], data['kk']):
                    expected = backend.update(step, kk)
                    actual = predictor.update(step, kk)
                    expected['config']['burn_in_intervals'] = 10
                    self.assertEqual({key: actual[key] for key in expected}, expected)
                    self.assertEqual(actual['method'], 'kk_slope_burnin_v1')
                    self.assertEqual(actual['new_warning'], actual['warning'] is not None
                                     and actual['warning']['issued_at'] == int(step))
                    json.dumps(actual, allow_nan=False)
                self.assertEqual(actual['warning'] is None, task == 'copy')

    def test_status_lifecycle_and_exact_expiry(self):
        predictor = OnlineGrokkingPredictor(PredictionConfig(
            burn_in_intervals=2, width=2, warmup=3, persistence=2, horizon=2))
        empty = predictor.report()
        self.assertEqual(empty['status'], 'waiting')
        self.assertFalse(empty['new_warning'])
        self.assertIsNone(empty['observed_at'])
        for step in (50, 60):
            self.assertEqual(predictor.update(step, .1)['status'], 'burn_in')
        for step in (70, 80):
            self.assertEqual(predictor.update(step, .1)['status'], 'warming_up')
        self.assertEqual(predictor.report()['retained_start'], 70)
        self.assertEqual(predictor.report()['burn_in_until'], 70)
        for step, kk in ((90, .1), (100, .2)):
            self.assertEqual(predictor.update(step, kk)['status'], 'monitoring')
        issued = predictor.update(110, .3)
        self.assertEqual(issued['status'], 'forecast_active')
        self.assertTrue(issued['new_warning'])
        self.assertEqual(issued['warning']['issued_at'], 110)
        self.assertEqual(issued['warning']['expires_at'], 130)
        self.assertEqual(predictor.report(), issued)
        for step, kk in ((120, None), (130, float('nan')), (140, .4), (150, .1), (160, .4)):
            result = predictor.update(step, kk)
            self.assertFalse(result['new_warning'])
            self.assertEqual(result['warning'], issued['warning'])
            self.assertEqual(result['status'], 'forecast_active' if step <= 130
                             else 'forecast_expired')
            json.dumps(result, allow_nan=False)

    def test_missing_values_and_gaps_restart_warmup(self):
        predictor = OnlineGrokkingPredictor(PredictionConfig(
            burn_in_intervals=0, width=2, warmup=3, threshold=1))
        for step in (0, 10):
            self.assertEqual(predictor.update(step, .1)['status'], 'warming_up')
        self.assertEqual(predictor.update(20, .1)['status'], 'monitoring')
        for step, kk in ((30, None), (40, .1), (50, .1)):
            self.assertEqual(predictor.update(step, kk)['status'], 'warming_up')
        self.assertEqual(predictor.update(60, .1)['status'], 'monitoring')
        for step in (80, 90):
            result = predictor.update(step, .1)
            self.assertEqual(result['status'], 'warming_up')
            self.assertEqual(result['cadence_steps'], 10)
        self.assertEqual(predictor.update(100, .1)['status'], 'monitoring')
        self.assertEqual(predictor.update(110, float('nan'))['status'], 'warming_up')

    def test_score_window_longer_than_warmup_remains_warming_up(self):
        predictor = OnlineGrokkingPredictor(PredictionConfig(
            burn_in_intervals=0, width=5, warmup=2, threshold=1))
        for step in range(4):
            self.assertEqual(predictor.update(step, .1)['status'], 'warming_up')
        self.assertEqual(predictor.update(4, .1)['status'], 'monitoring')

    def test_invalid_updates_are_atomic_before_and_after_burnin(self):
        for observations in (0, 1, 15, 22):
            with self.subTest(observations=observations):
                predictor = OnlineGrokkingPredictor()
                for step in range(observations):
                    predictor.update(step, .01 * step)
                before = predictor.report()
                for step, kk in ((-1, .1), (True, .1), (1.5, .1), ('30', .1),
                                 (observations, True), (observations, -.1),
                                 (observations, .51), (observations, float('inf')),
                                 (observations, '.1'), (observations, [0.1])):
                    with self.subTest(step=step, kk=kk), self.assertRaises(ValueError):
                        predictor.update(step, kk)
                    self.assertEqual(predictor.report(), before)
                if observations:
                    with self.assertRaises(ValueError):
                        predictor.update(observations - 1, .1)
                    self.assertEqual(predictor.report(), before)
                self.assertEqual(predictor.update(observations, .1)['observed_at'], observations)

    def test_reports_are_detached_from_configuration_and_warning(self):
        predictor = OnlineGrokkingPredictor(PredictionConfig(
            burn_in_intervals=0, width=2, warmup=2, persistence=1))
        predictor.update(0, .1)
        result = predictor.update(10, .2)
        original = predictor.report()
        result['config']['width'] = 99
        result['config']['burn_in_intervals'] = 99
        result['warning']['issued_at'] = 99
        result['status'] = 'changed'
        self.assertEqual(predictor.report(), original)
        self.assertEqual(predictor.config.width, 2)
        self.assertEqual(predictor.config.burn_in_intervals, 0)

    def test_clock_rescaling_preserves_scores_and_decisions(self):
        left, right = OnlineGrokkingPredictor(), OnlineGrokkingPredictor()
        values = [.1] * 10 + [.1 + .01 * i for i in range(25)] + [None] + [.1] * 10
        for step, kk in enumerate(values):
            a = left.update(step, kk)
            b = right.update(100 + 7 * step, kk)
            for key in ('config', 'method', 'score', 'signed_score', 'status', 'new_warning'):
                self.assertEqual(a[key], b[key])
            for key in ('observed_at', 'retained_start', 'burn_in_until',
                        'early_rise_confirmed_at'):
                self.assertEqual(b[key], None if a[key] is None else 100 + 7 * a[key])
            self.assertEqual(b['cadence_steps'], None if a['cadence_steps'] is None
                             else 7 * a['cadence_steps'])
            if a['warning'] is not None:
                for key in ('issued_at', 'event_time', 'expires_at'):
                    self.assertEqual(b['warning'][key], 100 + 7 * a['warning'][key])
                self.assertEqual(b['warning']['cadence_steps'], 7 * a['warning']['cadence_steps'])
                for key in ('score', 'family', 'direction', 'horizon_intervals'):
                    self.assertEqual(a['warning'][key], b['warning'][key])

    def test_prefix_and_discarded_values_invariance(self):
        data = load_example('addition')
        uninterrupted = OnlineGrokkingPredictor()
        snapshots = [uninterrupted.update(step, kk)
                     for step, kk in zip(data['step'], data['kk'])]
        for length in (1, 10, 11, 20, 50, 100):
            replay = OnlineGrokkingPredictor()
            for i in range(length):
                result = replay.update(data['step'][i], data['kk'][i])
                self.assertEqual(result, snapshots[i])
        left, right = OnlineGrokkingPredictor(), OnlineGrokkingPredictor()
        for step in range(10):
            left.update(step, .49)
            right.update(step, None)
        for step in range(10, 30):
            self.assertEqual(left.update(step, .01 * step), right.update(step, .01 * step))


if __name__ == '__main__':
    unittest.main()
