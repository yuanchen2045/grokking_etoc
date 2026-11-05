import unittest
import numpy as np
from grokking_etoc import SignalMonitor, fit_change_point
from grokking_etoc.datasets import load_example


class ReplayTests(unittest.TestCase):
    def test_all_bundled_prefixes_match_archive(self):
        for task in ['addition','multiplication','copy']:
            trace = load_example(task)
            monitor = SignalMonitor()
            for i, step in enumerate(trace['step']):
                qk, kk = trace['qk'][i], trace['kk'][i]
                r = monitor.observe_signals(int(step), qk=None if np.isnan(qk) else qk, kk=kk)
                for family in ['qk','kk']:
                    expected = trace['expected_'+family+'_time'][i]
                    self.assertEqual(r[family]['time'], None if np.isnan(expected) else int(expected))

    def test_known_addition_seed6_window(self):
        trace = load_example()
        self.assertEqual(fit_change_point(trace['step'], trace['kk'], observed_at=10000).time, 4600)
        self.assertEqual(fit_change_point(trace['step'], trace['qk'], observed_at=10000).time, 8300)

    def test_real_alert_issuance_is_distinct_from_event_time(self):
        trace = load_example()
        m = SignalMonitor(enable_prediction=True)
        at_first = None
        for step, kk in zip(trace['step'], trace['kk']):
            r = m.observe_signals(int(step), kk=kk)
            if r['forecast']['first_alert'] is not None and at_first is None:
                at_first = r
        self.assertEqual(at_first['observed_at'],3800)
        self.assertEqual(at_first['forecast']['first_alert'],{'issued_at':3800,'event_time':2500})
        self.assertEqual(m.report()['forecast']['first_alert'],at_first['forecast']['first_alert'])
        self.assertIsNone(m.report()['response_interval'])
        control = load_example('copy')
        m = SignalMonitor(enable_prediction=True)
        for step, kk in zip(control['step'],control['kk']):
            m.observe_signals(int(step),kk=kk)
        self.assertIsNone(m.report()['forecast']['first_alert'])


if __name__ == '__main__':
    unittest.main()
