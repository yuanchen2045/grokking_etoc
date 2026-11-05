import unittest
from unittest.mock import patch
import numpy as np
from grokking_etoc import SignalMonitor, ETOCMonitor, DecisionConfig, locate_grokking
from grokking_etoc.datasets import load_example


class LocalizationWorkflowTests(unittest.TestCase):
    def test_default_does_not_construct_or_run_prediction(self):
        with patch('grokking_etoc.monitor.OnlineDecisionRule', side_effect=AssertionError('prediction called')):
            monitor = SignalMonitor()
            report = monitor.observe_signals(0,kk=.1,qk=None)
            self.assertFalse(report['prediction_enabled'])
            self.assertIsNone(report['forecast'])
            self.assertIsNone(report['response'])
            self.assertIsNone(report['decision_config'])
            result = monitor.localize(grokking_time=0)
            self.assertEqual(result['status'],'unresolved')
            etoc = ETOCMonitor(track_response=False)
            etoc.observe(0,np.zeros((2,1,1,3)),np.ones((2,1,1,3)))
            self.assertFalse(etoc.report()['prediction_enabled'])

    def test_recorded_history_localizes_without_mutation_or_extra_gates(self):
        trace = load_example()
        monitor = SignalMonitor()
        for t,kk,qk in zip(trace['step'],trace['kk'],trace['qk']):
            monitor.observe_signals(int(t),kk=kk,qk=None if np.isnan(qk) else qk)
        before = monitor.report()
        actual = monitor.localize(horizon=10000,test_accuracy=trace['test_accuracy'])
        expected = locate_grokking(trace['step'],trace['kk'],trace['qk'],horizon=10000,
                                   test_accuracy=trace['test_accuracy'])
        self.assertEqual(actual,expected)
        self.assertEqual(monitor.report(),before)
        self.assertEqual(actual['interval'],[4600,8300])
        self.assertEqual(actual['grokking_time'],6500)
        self.assertIs(actual['inside_interval'],True)

    def test_prototype_must_be_explicit_and_cannot_change_localization(self):
        with self.assertRaises(ValueError):
            SignalMonitor(decision_config=DecisionConfig())
        plain = SignalMonitor()
        prototype = SignalMonitor(enable_prediction=True)
        for t in range(60):
            kk = .1 if t == 0 or t >= 20 else .3
            qk = .2 if t < 40 else .4
            plain.observe_signals(t*100,kk=kk,qk=qk)
            prototype.observe_signals(t*100,kk=kk,qk=qk)
        self.assertEqual(plain.localize(grokking_time=3000),prototype.localize(grokking_time=3000))
        self.assertIsNone(plain.report()['forecast'])
        self.assertIsNotNone(prototype.report()['forecast']['first_alert'])


if __name__ == '__main__':
    unittest.main()
