import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from grokking_etoc import ETOCMonitor, SignalMonitor, PredictionConfig, load_trace
from grokking_etoc.datasets import load_example
from grokking_etoc.traces import trace_from_records


class TraceMetricTests(unittest.TestCase):
    def test_metrics_do_not_change_analysis_or_prediction(self):
        trace = load_example()
        plain = SignalMonitor(prediction_config=PredictionConfig())
        with_metrics = SignalMonitor(prediction_config=PredictionConfig())
        for i, step in enumerate(trace['step']):
            signals = dict(kk=trace['kk'][i],
                           qk=None if np.isnan(trace['qk'][i]) else trace['qk'][i])
            expected = plain.observe_signals(int(step), **signals)
            actual = with_metrics.observe_signals(int(step), **signals, metrics={
                'train_loss': trace['train_ce'][i], 'test_loss': trace['test_ce'][i],
                'test_accuracy': trace['test_accuracy'][i]})
            self.assertEqual(actual, expected)
        self.assertEqual(plain.localize_stable(grokking_time=6500),
                         with_metrics.localize_stable(grokking_time=6500))

    def test_gaps_and_independent_copies(self):
        monitor = SignalMonitor()
        monitor.observe_signals(0, kk=.1, metrics={'train_loss': 0., 'test_loss': 2.})
        monitor.observe_signals(100, kk=.2, qk=.1)
        monitor.observe_signals(200, kk=.3, qk=.2, metrics={'train_loss': -1., 'test_loss': None})
        trace = monitor.to_trace()
        np.testing.assert_equal(trace['train_loss'], [0., np.nan, -1.])
        np.testing.assert_equal(trace['test_loss'], [2., np.nan, np.nan])
        np.testing.assert_equal(trace['qk'], [np.nan, .1, .2])
        trace['kk'][0] = 99
        self.assertEqual(monitor.records[0]['kk'], .1)

    def test_invalid_metrics_do_not_consume_observation(self):
        monitor = SignalMonitor(prediction_config=PredictionConfig())
        monitor.observe_signals(0, kk=.1)
        before = monitor.report()
        for metrics in [{'step': 8}, {'test_accuracy': 90}, {'train_loss': np.inf},
                        {'train_loss': True}, {'train_loss': 1j}, {'train_loss': '1'}]:
            with self.assertRaises(ValueError):
                monitor.observe_signals(100, kk=.2, metrics=metrics)
            self.assertEqual(before, monitor.report())
        monitor.observe_signals(100, kk=.2, metrics={'train_loss': 1.})

    def test_model_monitor_records_metrics_and_rejects_before_measurement(self):
        rng = np.random.default_rng(23)
        q, k = rng.normal(size=(2, 3, 2, 5)), rng.normal(size=(2, 3, 2, 5))
        monitor = ETOCMonitor(lag=1, track_response=False)
        with self.assertRaises(ValueError):
            monitor.observe(0, q, k, metrics={'test_accuracy': -1})
        self.assertEqual(monitor.records, [])
        self.assertIsNone(monitor.last_diagnostics)
        monitor.observe(0, q, k, metrics={'train_loss': .5, 'test_loss': 1.})
        self.assertEqual(monitor.to_trace()['train_loss'].tolist(), [.5])
        self.assertEqual(monitor.report()['measurement']['input_shape'], (2, 3, 2, 5))

    def test_save_load_json_csv_npz_parity(self):
        monitor = SignalMonitor()
        monitor.observe_signals(0, kk=.1, metrics={'train_loss': 2., 'test_loss': 3.})
        monitor.observe_signals(100, kk=.2, qk=.1, metrics={'train_loss': 1., 'test_loss': None})
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            json_path = monitor.save(directory/'monitor.json')
            csv_path = directory/'metrics.csv'
            with csv_path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(monitor.records[0]))
                writer.writeheader()
                writer.writerows(monitor.records)
            np.savez(directory/'trace.npz', **monitor.to_trace())
            for path in [json_path, csv_path, directory/'trace.npz']:
                actual = load_trace(path)
                for name, values in monitor.to_trace().items():
                    np.testing.assert_equal(actual[name], values)
            self.assertIsNone(json.loads(json_path.read_text())['records'][0]['qk'])

    def test_missing_fields_not_fabricated_and_steps_not_rounded(self):
        with self.assertRaises(ValueError):
            trace_from_records([{'step': '0'}, {'step': 1.5}])
        with self.assertRaises(ValueError):
            trace_from_records([{'step': '0'}, {'step': '1.5'}])
        trace = trace_from_records([{'step': 0, 'kk': .1}])
        self.assertNotIn('qk', trace)
        self.assertNotIn('train_loss', trace)
        self.assertEqual(SignalMonitor().to_trace()['step'].shape, (0,))


if __name__ == '__main__':
    unittest.main()
