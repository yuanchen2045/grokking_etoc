"""Paper cohort integrity and reproduction of the measured online table."""
import hashlib
from importlib.resources import files
import json
import unittest

import numpy as np

from grokking_etoc.benchmarks import load_paper_runs, load_prediction_runs
from grokking_etoc.check_prediction import check_prediction
from grokking_etoc.datasets import load_example
from grokking_etoc.prediction import OnlineGrokkingPredictor


class PaperReleaseTests(unittest.TestCase):
    def test_exact_paper_cohorts_and_archive_checksums(self):
        localization = load_paper_runs(include_controls=True)
        online = load_prediction_runs()
        self.assertEqual({(r['task'], r['seed']) for r in localization},
                         {(t, s) for t in ('addition', 'multiplication', 'copy') for s in range(8)})
        self.assertEqual({(r['task'], r['seed']) for r in online},
                         {(t, s) for t in ('addition', 'multiplication') for s in range(12, 20)}
                         | {('copy', s) for s in range(12, 16)})
        self.assertEqual((len(localization), len(online)), (24, 20))
        data = files('grokking_etoc').joinpath('data')
        manifest_text = data.joinpath('paper_release.json').read_text(encoding='utf-8')
        manifest = json.loads(manifest_text)
        self.assertEqual(manifest['distinct_runs'], 44)
        self.assertNotRegex(manifest_text, r'[A-Za-z]:[\\/]')
        for name, metadata in manifest['fixtures'].items():
            blob = data.joinpath(name).read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), metadata['sha256'])
            self.assertEqual(len(blob), metadata['size_bytes'])
        for run in localization + online:
            np.testing.assert_array_equal(run['step'], np.arange(0, 20001, 100))
            for field in ('kk', 'train_ce', 'test_ce', 'train_accuracy', 'test_accuracy'):
                self.assertEqual(run[field].shape, (201,))
                self.assertTrue(np.isfinite(run[field]).all())
        copy_controls = [r for r in online if r['task'] == 'copy']
        self.assertTrue(all(np.isnan(r['qk']).all() for r in copy_controls))
        original_copy = [r for r in localization if r['task'] == 'copy']
        self.assertTrue(all(np.isfinite(r['qk'][1:]).all() for r in original_copy))

    def test_existing_seed6_fixtures_are_subsets_not_additional_runs(self):
        for run in load_paper_runs(include_controls=True):
            if run['seed'] != 6:
                continue
            example = load_example(run['task'])
            for field in ('step', 'kk', 'qk', 'train_ce', 'test_ce', 'train_accuracy', 'test_accuracy'):
                np.testing.assert_array_equal(run[field], example[field])

    def test_online_table_reproduces_all_twenty_recorded_outcomes(self):
        result = check_prediction()  # Also compares all warning and Grokking times with the archive.
        summary = {r['task']: r for r in result['summary']}
        for task, hits, med, shortest, longest in (
            ('addition', 7, 700, 100, 2000),
            ('multiplication', 6, 750, 200, 1800),
            ('arithmetic_total', 13, 700, 100, 2000),
        ):
            row = summary[task]
            self.assertEqual((row['successes'], row['median_steps'], row['shortest_steps'], row['longest_steps']),
                             (hits, med, shortest, longest))
        self.assertEqual(summary['copy']['false_warnings'], 0)
        self.assertEqual(summary['copy']['runs'], 4)
        self.assertEqual(sum(r['outcome'] == 'too_early' for r in result['runs']), 2)
        self.assertEqual(sum(r['outcome'] == 'late' for r in result['runs']), 1)
        boundary = next(r for r in result['runs'] if r['task'] == 'addition' and r['seed'] == 15)
        self.assertEqual((boundary['steps_before_grokking'], boundary['outcome']), (2000, 'success'))

    def test_actual_warning_waits_for_ten_retained_samples_and_two_checks(self):
        run = next(r for r in load_prediction_runs() if r['task'] == 'addition' and r['seed'] == 12)
        predictor = OnlineGrokkingPredictor()
        for step, kk in zip(run['step'], run['kk']):
            state = predictor.update(int(step), float(kk))
            if step < 1900:
                self.assertFalse(state['new_warning'])
            if step == 2000:
                self.assertIsNone(state['warning'])
                self.assertGreaterEqual(state['score'], .05)
            if step == 2100:
                self.assertTrue(state['new_warning'])
                self.assertEqual(state['warning']['issued_at'], 2100)
                break

    def test_returned_online_arrays_are_independent(self):
        first = load_prediction_runs()
        first[0]['kk'][:] = 0
        first[0]['expected']['warning_time'] = -10
        again = load_prediction_runs()
        self.assertGreater(float(again[0]['kk'].max()), 0)
        self.assertEqual(again[0]['expected']['warning_time'], 2100)


if __name__ == '__main__':
    unittest.main()
