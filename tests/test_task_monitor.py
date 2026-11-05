import json
import unittest
import numpy as np
from grokking_etoc import ETOCMonitor, SignalMonitor, same_step_kk_pairs, temporal_qk


class TaskMonitorTests(unittest.TestCase):
    def test_continuous_inputs_odd_heads_and_dimension(self):
        rng = np.random.default_rng(71)
        q, k = rng.normal(size=(2, 4, 3, 2, 5))
        m = ETOCMonitor(lag=10, max_key_pairs=7)
        first = m.observe(0, q, k)
        self.assertEqual(first['measurement']['lift']['original_dim'], 5)
        self.assertEqual(first['measurement']['lift']['lifted_dim'], 6)
        self.assertEqual(first['measurement']['effective_theta'], np.sqrt(5))
        pairs = np.asarray(first['measurement']['key_pairs'])
        pq, pk = np.pad(q, ((0,0),(0,0),(0,0),(0,1))), np.pad(k, ((0,0),(0,0),(0,0),(0,1)))
        self.assertEqual(m.records[0]['kk'], same_step_kk_pairs(pk, pairs, theta=np.sqrt(5))['value'])
        q1, k1 = q + rng.normal(scale=.03, size=q.shape), k + rng.normal(scale=.03, size=k.shape)
        result = m.observe(10, q1, k1)
        q1p, k1p = np.pad(q1, ((0,0),(0,0),(0,0),(0,1))), np.pad(k1, ((0,0),(0,0),(0,0),(0,1)))
        self.assertEqual(m.records[-1]['qk'], temporal_qk(q1p, k1p, pq, pk, theta=np.sqrt(5), lag=10)['value'])
        self.assertEqual(result['measurement']['key_pairs'], first['measurement']['key_pairs'])
        json.dumps(result, allow_nan=False)

    def test_context_dependent_keys_and_single_probe_custom_pairs(self):
        rng = np.random.default_rng(7)
        q, k = rng.normal(size=(2, 1, 5, 3, 3))
        pairs = np.array([[[0,0],[0,1]], [[0,1],[0,2]]])
        m = ETOCMonitor(key_pairs=pairs, lag=1)
        pairs[:] = 0
        r = m.observe(0, q, k)
        self.assertTrue(r['measurement']['lift']['padded'])
        self.assertEqual(len(r['measurement']['key_pairs']), 2)
        self.assertEqual(r['measurement']['input_shape'][1], 5)

    def test_invalid_first_observation_does_not_bind_geometry(self):
        m = ETOCMonitor(lag=1)
        q = np.zeros((3,3,2,5))
        with self.assertRaises(ValueError):
            m.observe(0, q, q.astype(complex))
        self.assertEqual(m.records, [])
        self.assertIsNone(m.report()['measurement']['lift'])
        m.observe(0,q,q)
        with self.assertRaises(ValueError):
            m.observe(1, np.zeros((3,3,2,6)), np.zeros((3,3,2,6)))
        self.assertEqual(len(m.records), 1)

    def test_report_has_no_state_mutation_and_qk_never_affects_forecast(self):
        a, b = SignalMonitor(enable_prediction=True), SignalMonitor(enable_prediction=True)
        for i in range(60):
            kk = .1 if i == 0 or i >= 20 else .3
            ra = a.observe_signals(i*100, kk=kk, qk=None)
            rb = b.observe_signals(i*100, kk=kk, qk=.2 if i < 40 else .4)
            self.assertEqual(ra['forecast'], rb['forecast'])
            self.assertEqual(ra, a.report())
        self.assertIsNotNone(ra['forecast']['first_alert'])
        self.assertIsNone(ra['response_interval'])
        self.assertEqual(rb['response_interval'], [2000,4000])

    def test_optional_response_does_not_change_kk(self):
        rng = np.random.default_rng(17)
        q, k = rng.normal(size=(2,3,1,2,4))
        a = ETOCMonitor(lag=1, enable_prediction=True)
        b = ETOCMonitor(lag=1, track_response=False, enable_prediction=True)
        for step in range(2):
            q = q + rng.normal(scale=.1, size=q.shape)
            k = k + rng.normal(scale=.1, size=k.shape)
            ra, rb = a.observe(step,q,k), b.observe(step,q,k)
            self.assertEqual(ra['forecast'], rb['forecast'])
            self.assertEqual(a.records[-1]['kk'], b.records[-1]['kk'])
            self.assertEqual(b.records[-1]['qk_status'], 'disabled')
        self.assertIsNotNone(a.records[-1]['qk'])
        self.assertIsNone(b.records[-1]['qk'])

    def test_configuration_rejections(self):
        for kwargs in ({'odd_dimension':'auto'}, {'precision':'bad'}, {'kk_mode':'bad'},
                       {'kk_quantile':float('nan')}, {'kk_quantile':1j}, {'theta':-1}, {'pair_seed':-1},
                       {'max_key_pairs':True}, {'query_positions':[True]},
                       {'key_pairs':[[[0,0],[1,0]]], 'kk_positions':[0]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ETOCMonitor(**kwargs)

    def test_report_geometry_metadata_is_detached(self):
        m = ETOCMonitor(theta=[1.,2.], track_response=False)
        r = m.observe(0,np.zeros((2,1,1,3)),np.zeros((2,1,1,3)))
        r['measurement']['lift']['original_dim'] = 999
        r['measurement']['effective_theta'][0] = 999
        self.assertEqual(m.report()['measurement']['lift']['original_dim'],3)
        self.assertEqual(m.report()['measurement']['effective_theta'],[1.,2.])


if __name__ == '__main__':
    unittest.main()
