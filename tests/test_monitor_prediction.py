"""KK-only prediction, localization independence and saved output."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from grokking_etoc import ETOCMonitor, SignalMonitor, OnlineGrokkingPredictor, PredictionConfig
from grokking_etoc.datasets import load_example


class MonitorPredictionTests(unittest.TestCase):
    def test_signal_predictions_match_standalone_without_changing_localization(self):
        trace = load_example('addition')
        plain = SignalMonitor()
        active = SignalMonitor(prediction_config=PredictionConfig())
        standalone = OnlineGrokkingPredictor()
        for t, kk, qk in zip(trace['step'], trace['kk'], trace['qk']):
            step = int(t); kk = float(kk); qk = None if np.isnan(qk) else float(qk)
            a = plain.observe_signals(step, kk=kk, qk=qk)
            b = active.observe_signals(step, kk=kk, qk=qk)
            c = standalone.update(step, kk)
            self.assertEqual(b['prediction'], c)
            for name in ['kk', 'qk', 'stability', 'candidate_interval']:
                self.assertEqual(a[name], b[name])
        self.assertTrue(b['prediction_enabled'])
        self.assertFalse(a['prediction_enabled'])
        self.assertIsNone(a['prediction'])
        self.assertEqual(plain.localize_stable(grokking_time=6500),active.localize_stable(grokking_time=6500))

    def test_qk_never_changes_prediction(self):
        left = SignalMonitor(prediction_config=PredictionConfig())
        right = SignalMonitor(prediction_config=PredictionConfig())
        trace = load_example('addition')
        for t, kk in zip(trace['step'][:40], trace['kk'][:40]):
            a = left.observe_signals(int(t),kk=float(kk),qk=None)
            b = right.observe_signals(int(t),kk=float(kk),qk=float(t)/100)
            self.assertEqual(a['prediction'],b['prediction'])

    def test_prediction_validation_is_atomic_for_localization(self):
        monitor = SignalMonitor(prediction_config=PredictionConfig())
        monitor.observe_signals(0,kk=.1)
        before = monitor.report()
        for kk in [True, -.1, .6, '0.2']:
            with self.assertRaises((ValueError,TypeError)): monitor.observe_signals(100,kk=kk)
            self.assertEqual(monitor.report(),before)
        with self.assertRaises(ValueError): monitor.observe_signals(100,kk=.2,qk=float('inf'))
        self.assertEqual(monitor.report(),before)

    def test_actual_measurements_and_saved_state(self):
        rng = np.random.default_rng(17)
        monitor = ETOCMonitor(prediction_config=PredictionConfig(),track_response=False)
        direct = OnlineGrokkingPredictor()
        for step in range(0,1300,100):
            q = rng.normal(size=(3,1,2,4))*.1
            state = monitor.observe(step,q,q)
            kk = monitor.records[-1]['kk']
            self.assertEqual(state['prediction'],direct.update(step,kk))
        with tempfile.TemporaryDirectory() as directory:
            path = monitor.save(Path(directory)/'monitor.json')
            saved = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(saved['report']['prediction'],state['prediction'])

    def test_rejected_fit_does_not_issue_a_warning_or_poison_history(self):
        config = PredictionConfig(burn_in_intervals=0,width=2,warmup=2,persistence=1)
        monitor = SignalMonitor(min_segment=1,prediction_config=config)
        monitor.observe_signals(0,kk=.1,qk=-1e308)
        before = monitor.report()
        for step,qk in [(1,1e308),(2**64,0.)]:
            with self.assertRaises((ValueError,OverflowError)):
                monitor.observe_signals(step,kk=.2,qk=qk)
            self.assertEqual(monitor.report(),before)
            self.assertEqual(len(monitor.records),1)
        accepted = monitor.observe_signals(1,kk=.2,qk=-1e308)
        self.assertTrue(accepted['prediction']['new_warning'])

    def test_legacy_and_new_configuration_do_not_mix(self):
        with self.assertRaises(ValueError):
            SignalMonitor(enable_prediction=True,prediction_config=PredictionConfig())
        with self.assertRaises(TypeError): SignalMonitor(prediction_config={})


if __name__ == '__main__':
    unittest.main()
