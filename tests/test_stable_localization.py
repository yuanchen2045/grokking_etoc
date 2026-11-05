import unittest
import numpy as np
from grokking_etoc import SignalMonitor, StabilityConfig, locate_stable_grokking


class StableLocalizationTests(unittest.TestCase):
    def setUp(self):
        self.steps = np.arange(101)*100
        self.kk = np.where(self.steps < 2000,.1,.3)
        self.qk = np.where(self.steps < 4000,.2,.4)

    def test_streaming_matches_batch_and_is_reference_blind(self):
        m = SignalMonitor()
        for t,k,q in zip(self.steps,self.kk,self.qk):
            m.observe_signals(int(t),kk=k,qk=q)
        before = m.report()
        inside = m.localize_stable(grokking_time=3000)
        outside = m.localize_stable(grokking_time=1500)
        batch = locate_stable_grokking(self.steps,self.kk,self.qk,grokking_time=3000)
        self.assertEqual(inside,batch)
        self.assertEqual(m.report(),before)
        self.assertEqual(inside['first']['interval'],[2000,4000])
        self.assertEqual(inside['first']['interval'],outside['first']['interval'])
        self.assertEqual(inside['first']['confirmed_at'],outside['first']['confirmed_at'])
        self.assertEqual(inside['first']['status'],'inside')
        self.assertEqual(outside['first']['status'],'outside')
        self.assertFalse(inside['selection_uses_reference'])
        self.assertFalse(inside['prediction_enabled'])

    def test_future_values_do_not_change_prefix(self):
        until = 7000
        m = self.steps <= until
        kk,qk = self.kk.astype(object),self.qk.astype(object)
        kk[~m],qk[~m] = 'future',2j
        full = locate_stable_grokking(self.steps,kk,qk,until=until,grokking_time=3000)
        prefix = locate_stable_grokking(self.steps[m],self.kk[m],self.qk[m],grokking_time=3000)
        self.assertEqual(full,prefix)

    def test_reference_availability_is_separate_from_selection(self):
        accuracy = np.where(self.steps < 8000,.1,1.)
        result = locate_stable_grokking(self.steps,self.kk,self.qk,test_accuracy=accuracy)
        self.assertLess(result['first']['confirmed_at'],8000)
        self.assertEqual(result['first']['at_confirmation']['status'],'unresolved')
        self.assertEqual(result['first']['status'],'outside')
        self.assertEqual(result['reference']['confirmed_at'],8200)
        prefix = locate_stable_grokking(self.steps,self.kk,self.qk,until=7000,test_accuracy=accuracy)
        self.assertEqual(prefix['first']['interval'],result['first']['interval'])
        self.assertEqual(prefix['first']['status'],'unresolved')

    def test_time_unit_rescaling_keeps_decisions(self):
        a = locate_stable_grokking(self.steps,self.kk,self.qk,grokking_time=3000)
        b = locate_stable_grokking(self.steps*10,self.kk,self.qk,grokking_time=30000)
        self.assertEqual(b['first']['confirmed_at'],10*a['first']['confirmed_at'])
        self.assertEqual(b['first']['interval'],[10*x for x in a['first']['interval']])
        self.assertEqual(a['first']['status'],b['first']['status'])
        self.assertEqual(b['resolved_tolerance_steps'],10*a['resolved_tolerance_steps'])

    def test_missing_observation_closes_episode_without_erasing_first(self):
        qk = self.qk.copy()
        qk[75] = np.nan
        result = locate_stable_grokking(self.steps,self.kk,qk,grokking_time=3000)
        self.assertGreaterEqual(len(result['episodes']),2)
        self.assertEqual(result['first']['closed_at'],7500)
        self.assertEqual(result['first']['interval'],[2000,4000])
        self.assertGreater(result['current']['confirmed_at'],7500)

    def test_missing_reference_or_no_stability_stays_unresolved(self):
        result = locate_stable_grokking(self.steps,self.kk,self.qk)
        self.assertIsNotNone(result['first'])
        self.assertEqual(result['first']['status'],'unresolved')
        flat = locate_stable_grokking(self.steps,np.ones(101),np.ones(101),grokking_time=3000)
        self.assertIsNone(flat['first'])
        self.assertIsNone(flat['current'])
        self.assertEqual(flat['status'],'unresolved')
        empty = locate_stable_grokking([],[],[])
        self.assertEqual(empty['episodes'],[])
        self.assertIsNone(empty['observed_at'])

    def test_config_and_bad_reference_errors(self):
        config = StabilityConfig(window=4,tolerance_steps=0)
        result = locate_stable_grokking(self.steps,self.kk,self.qk,config=config,grokking_time=3000)
        self.assertEqual(result['config']['window'],4)
        self.assertEqual(result['resolved_tolerance_steps'],0)
        with self.assertRaises(ValueError):
            locate_stable_grokking(self.steps,self.kk,self.qk,grokking_time=3000,test_accuracy=np.ones(101))


if __name__ == '__main__':
    unittest.main()
