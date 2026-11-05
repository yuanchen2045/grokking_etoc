"""Exercise CLI defaults and overrides against the public localization API."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from grokking_etoc import locate_stable_grokking
from grokking_etoc.check_stability import main


class CheckStabilityCLITests(unittest.TestCase):
    def setUp(self):
        steps = np.arange(101) * 100
        self.trace = {
            'task': 'addition', 'seed': 0, 'step': steps,
            'kk': np.where(steps < 2000, .1, .3),
            'qk': np.where(steps < 4000, .2, .4),
            'test_accuracy': np.where(steps < 3000, .1, 1.),
        }

    def invoke(self, arguments, window):
        with tempfile.TemporaryDirectory() as folder:
            with patch('grokking_etoc.check_stability.load_paper_runs', return_value=[self.trace]):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = main(['--output', folder, *arguments])
            path = Path(folder) / f'paper_stability_w{window}'
            self.assertTrue(path.with_suffix('.csv').is_file())
            self.assertEqual(json.loads(path.with_suffix('.json').read_text()), result)
            return result['runs'][0]['report']

    def test_default_cli_matches_default_api(self):
        report = self.invoke([], 20)
        trace = self.trace
        expected = locate_stable_grokking(
            trace['step'], trace['kk'], trace['qk'], test_accuracy=trace['test_accuracy'])
        self.assertEqual(report, expected)
        # Fits enter the 200-step tolerance at 4700, before reaching the exact split.
        self.assertEqual(report['first']['window_started_at'], 4700)
        self.assertEqual(report['first']['confirmed_at'], 6600)
        self.assertEqual(report['first']['interval'], [2000, 4000])
        self.assertEqual(report['status'], 'inside')
        self.assertFalse(report['prediction_enabled'])

    def test_longer_window_remains_explicitly_available(self):
        report = self.invoke(['--window', '30'], 30)
        self.assertEqual(report['config']['window'], 30)
        self.assertEqual(report['first']['window_started_at'], 4700)
        self.assertEqual(report['first']['confirmed_at'], 7600)
        self.assertEqual(report['first']['interval'], [2000, 4000])
        self.assertEqual(report['status'], 'inside')


if __name__ == '__main__':
    unittest.main()
