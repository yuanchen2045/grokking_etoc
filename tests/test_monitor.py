import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from grokking_etoc import ETOCMonitor, SignalMonitor, temporal_qk, same_step_kk


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.tokens = np.array([[0,1,2], [1,0,2], [2,2,2]])
        rng = np.random.default_rng(4)
        self.q0 = rng.normal(size=(3,1,3,4))
        self.k0 = rng.normal(size=(3,1,3,4))
        self.q1 = self.q0 + rng.normal(scale=.05, size=self.q0.shape)
        self.k1 = self.k0 + rng.normal(scale=.05, size=self.k0.shape)

    def test_matches_direct_kernel_and_saves_json(self):
        m = ETOCMonitor(self.tokens, lag=100)
        m.observe(0, self.q0, self.k0)
        r = m.observe(100, self.q1, self.k1)
        direct = temporal_qk(self.q1, self.k1, self.q0, self.k0)
        self.assertEqual(m.records[-1]['qk'], direct['value'])
        self.assertEqual(m.records[-1]['kk'], same_step_kk(self.k1,self.tokens)['value'])
        self.assertEqual(r['observed_at'],100)
        self.assertEqual(m.records[0]['qk_status'], 'missing_previous_observation')
        with tempfile.TemporaryDirectory() as d:
            path = m.save(Path(d)/'report.json')
            data = json.loads(path.read_text())
            self.assertEqual(data['records'][0]['qk'],None)
            self.assertEqual(data['report']['measurement']['lag_steps'],100)

    def test_bad_observation_does_not_mutate_history(self):
        m = ETOCMonitor(self.tokens)
        m.observe(0,self.q0,self.k0)
        with self.assertRaises(ValueError):
            m.observe(50,self.q1,self.k1)
        self.assertEqual(len(m.records),1)
        with self.assertRaises(ValueError):
            m.observe(100,self.q1.astype(complex),self.k1)
        self.assertEqual(len(m.records),1)

    def test_snapshot_copies_and_undefined_zero(self):
        m = ETOCMonitor(self.tokens)
        q, k = self.q0.copy(), self.k0.copy()
        m.observe(0,q,k)
        q[:] = 100
        k[:] = 100
        m.observe(100,self.q0,self.k0)
        self.assertIsNone(m.records[-1]['qk'])
        self.assertEqual(m.records[-1]['qk_status'],'numerically_unresolved')


if __name__ == '__main__':
    unittest.main()
