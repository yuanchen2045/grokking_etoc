"""Small deterministic plotting checks; these fixtures are not research results."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from grokking_etoc.change_points import fit_change_point
from grokking_etoc.plotting import export_figures, plot_trace, _prefix_change_times, _trace_data


HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None
if HAS_MATPLOTLIB:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure


def recorded_fixture(n=31):
    return {
        'step': np.arange(n) * 100,
        'qk': np.arange(n, dtype=float),
        'kk': np.r_[np.zeros(n - 3), np.ones(3)],
        'train_loss': np.linspace(2, .02, n),
        'test_loss': np.linspace(3, .1, n),
    }


@unittest.skipUnless(HAS_MATPLOTLIB, 'optional matplotlib dependency is unavailable')
class FigureExportTests(unittest.TestCase):
    def setUp(self):
        # A workspace-local directory also supports restricted Windows test runs.
        self.temporary = tempfile.TemporaryDirectory(
            prefix='plotting_test_', dir=Path(__file__).resolve().parents[1])
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(plt.close, 'all')

    def capture(self, traces, **kwargs):
        with patch.object(Figure, 'savefig', autospec=True) as save:
            paths = export_figures(traces, self.directory / 'captured', **kwargs)
        return paths, {Path(call.args[1]).stem: call.args[0] for call in save.call_args_list}

    def assert_no_export(self, traces, **kwargs):
        destination = self.directory / 'rejected'
        with patch.object(Figure, 'savefig', autospec=True) as save:
            with self.assertRaises(ValueError):
                export_figures(traces, destination, **kwargs)
            save.assert_not_called()
        self.assertFalse(destination.exists())

    def test_import_does_not_load_matplotlib(self):
        code = (
            'import sys; from grokking_etoc.plotting import export_figures; '
            'assert "matplotlib" not in sys.modules'
        )
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_paper_curve_cutoff_keeps_complete_horizon_history(self):
        from grokking_etoc.benchmarks import load_paper_runs
        trace = next(r for r in load_paper_runs() if r['task'] == 'addition' and r['seed'] == 6)
        _, figures = self.capture(trace, curve_horizon=10000)
        for name, family in (('query_key', 'qk'), ('key_key', 'kk')):
            loss, signal = figures[name].axes
            self.assertEqual(loss.lines[0].get_xdata()[-1], 10000)
            fitted = fit_change_point(trace['step'], trace[family], observed_at=10000).time
            self.assertEqual(signal.lines[1].get_xdata()[0], fitted)
        self.assertEqual(figures['horizon'].axes[0].lines[0].get_xdata()[-1], 20000)
        for cutoff in (-1, True, .5, float('nan')):
            self.assert_no_export(trace, curve_horizon=cutoff)

    def test_measured_eight_seed_labels_fit_inside_canvas(self):
        from grokking_etoc.benchmarks import load_paper_runs
        runs = {f"Seed {run['seed']}": run for run in load_paper_runs()
                if run['task'] == 'addition'}
        _, figures = self.capture(runs)
        for figure in figures.values():
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            renderer = canvas.get_renderer()
            width, height = canvas.get_width_height()
            boxes = [ax.get_tightbbox(renderer) for ax in figure.axes]
            boxes += [legend.get_window_extent(renderer) for legend in figure.legends]
            boxes.append(figure._supxlabel.get_window_extent(renderer))
            for box in boxes:
                self.assertGreaterEqual(box.x0, 0)
                self.assertGreaterEqual(box.y0, 0)
                self.assertLessEqual(box.x1, width)
                self.assertLessEqual(box.y1, height)

    def test_exact_pdf_outputs_and_optional_png(self):
        trace = recorded_fixture()
        trace['train_ce'] = trace.pop('train_loss')
        trace['test_ce'] = trace.pop('test_loss')
        before = plt.get_fignums()
        paths = export_figures(trace, self.directory / 'exports', min_segment=2, png=True)
        self.assertEqual(set(paths), {'query_key', 'key_key', 'horizon'})
        self.assertEqual(len(list((self.directory / 'exports').glob('*.pdf'))), 3)
        self.assertEqual(len(list((self.directory / 'exports').glob('*.png'))), 3)
        for name, path in paths.items():
            self.assertIsInstance(path, Path)
            self.assertEqual(path.name, f'{name}.pdf')
            self.assertTrue(path.read_bytes().startswith(b'%PDF-'))
        self.assertEqual(plt.get_fignums(), before)

    def test_every_prefix_exactly_matches_original_fitter(self):
        trace = recorded_fixture()
        trace['qk'][[7, 11]] = np.nan
        data = _trace_data(trace, None, 'auto')
        changes = _prefix_change_times(data, min_segment=2)
        seen_tie = seen_boundary = False
        for family in ('qk', 'kk'):
            expected = []
            for end in range(1, len(trace['step']) + 1):
                result = fit_change_point(trace['step'][:end], trace[family][:end], min_segment=2)
                expected.append(result.time if result.valid else np.nan)
                seen_tie |= result.valid and result.tie_count > 1
                seen_boundary |= result.valid and (result.at_left_boundary or result.at_right_boundary)
            np.testing.assert_array_equal(changes[family], expected)
        self.assertTrue(seen_tie)
        self.assertTrue(seen_boundary)
        _, figures = self.capture(trace, min_segment=2)
        horizon_lines = figures['horizon'].axes[0].lines
        for line, family in zip(horizon_lines, ('kk', 'qk')):
            np.testing.assert_array_equal(line.get_xdata(), trace['step'])
            np.testing.assert_array_equal(line.get_ydata(), changes[family])
        altered = deepcopy(data)
        altered['qk'][21:] = -1000
        altered_changes = _prefix_change_times(altered, min_segment=2)
        np.testing.assert_array_equal(changes['qk'][:21], altered_changes['qk'][:21])

    def test_missing_values_and_nonpositive_losses_preserve_full_series(self):
        trace = recorded_fixture()
        trace['train_loss'] = trace['train_loss'].astype(object)
        trace['train_loss'][[1, 4, 10]] = [None, 0, -1]
        trace['test_loss'][8] = np.nan
        trace['qk'][3] = np.nan
        trace['kk'][:] = np.nan
        _, figures = self.capture(trace, min_segment=2)
        for name, family in [('query_key', 'qk'), ('key_key', 'kk')]:
            loss, signal = figures[name].axes
            self.assertEqual(loss.get_yscale(), 'linear')
            for line, field in zip(loss.lines, ('train_loss', 'test_loss')):
                np.testing.assert_array_equal(line.get_xdata(), trace['step'])
                np.testing.assert_array_equal(line.get_ydata(), np.asarray(trace[field], dtype=float))
            np.testing.assert_array_equal(signal.lines[0].get_ydata(), trace[family])
        self.assertTrue(np.isnan(figures['horizon'].axes[0].lines[0].get_ydata()).all())
        self.assert_no_export(trace, loss_scale='log')

    def test_loss_scaling_is_per_run_and_explicit_linear_is_honored(self):
        positive, zero = recorded_fixture(), recorded_fixture()
        zero['test_loss'][0] = 0
        _, figures = self.capture({'Seed 0': positive, 'Seed 1': zero}, min_segment=2)
        self.assertEqual([ax.get_yscale() for ax in figures['query_key'].axes[::2]], ['log', 'linear'])
        _, linear = self.capture(positive, loss_scale='linear', min_segment=2)
        self.assertEqual(linear['query_key'].axes[0].get_yscale(), 'linear')

    def test_validation_finishes_before_any_output(self):
        good = recorded_fixture()
        missing = recorded_fixture()
        del missing['test_loss']
        with self.assertRaisesRegex(ValueError, 'test_loss'):
            export_figures({'Seed 0': good, 'Seed 1': missing}, self.directory / 'missing')
        self.assertFalse((self.directory / 'missing').exists())
        cases = [
            ('step', np.arange(31) + .5),
            ('step', np.zeros(31)),
            ('step', np.arange(31)[::-1]),
            ('step', np.r_[np.arange(30), np.inf]),
            ('qk', np.ones(30)),
            ('qk', np.ones((31, 1))),
            ('qk', np.ones(31, dtype=complex)),
            ('kk', np.r_[np.arange(30), np.inf]),
            ('train_loss', ['1'] * 31),
            ('test_loss', np.ones(31, dtype=complex)),
            ('test_loss', np.r_[np.arange(30), -np.inf]),
            ('test_accuracy', np.full(31, 1.1)),
            ('train_accuracy', np.full(31, np.inf)),
        ]
        for field, values in cases:
            with self.subTest(field=field, dtype=np.asarray(values).dtype):
                invalid = recorded_fixture()
                invalid[field] = values
                self.assert_no_export({'Seed 0': good, 'Seed 1': invalid})

    def test_invalid_configuration_or_references_write_nothing(self):
        trace = recorded_fixture()
        cases = [
            {'min_segment': 0}, {'min_segment': True}, {'columns': 0}, {'columns': True},
            {'loss_scale': 'symlog'}, {'png': 1}, {'accuracy_threshold': np.nan},
            {'accuracy_threshold': 1.1}, {'accuracy_threshold': '0.9'},
            {'accuracy_count': 0}, {'accuracy_cadence': 0},
            {'grokking_times': -1}, {'grokking_times': np.inf},
            {'grokking_times': 3100},
            {'grokking_times': 1 + 0j}, {'grokking_times': {'Seed 0': 100}},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                self.assert_no_export(trace, **kwargs)
        self.assert_no_export({'Seed 0': trace}, grokking_times=100)
        self.assert_no_export({'Seed 0': trace}, grokking_times={'other': 100})
        trace['step'] += 100
        self.assert_no_export(trace, grokking_times=0)

    def test_group_labels_shared_legends_reference_orientation_and_columns(self):
        traces = {f'Seed {i}': recorded_fixture() for i in range(5)}
        references = {'Seed 0': 1700, 'Seed 2': None, 'Seed 4': 2100}
        _, figures = self.capture(traces, grokking_times=references, min_segment=2, columns=9)
        for name in ('query_key', 'key_key'):
            figure = figures[name]
            self.assertEqual(len(figure.axes), 10)
            self.assertEqual([ax.get_title() for ax in figure.axes[::2]], list(traces))
            for index, label in enumerate(traces):
                for ax in figure.axes[index * 2:index * 2 + 2]:
                    dashed = [line for line in ax.lines
                              if line.get_linestyle() == '--' and line.get_color() == '#5F6872']
                    self.assertEqual(len(dashed), int(references.get(label) is not None))
                    if dashed:
                        np.testing.assert_array_equal(dashed[0].get_xdata(), [references[label]] * 2)
        horizon = figures['horizon']
        self.assertEqual([ax.get_title() for ax in horizon.axes], list(traces))
        self.assertEqual(len({round(ax.get_position().x0, 4) for ax in horizon.axes}), 4)
        self.assertEqual(horizon._supxlabel.get_text(), 'Training Steps T')
        self.assertEqual(horizon.axes[0].xaxis.get_major_formatter()(2000, 0), '2k')
        self.assertEqual(horizon.axes[0].yaxis.get_major_formatter()(2000, 0), '2k')
        self.assertTrue(horizon.axes[0].get_ylabel())
        self.assertFalse(horizon.axes[1].get_ylabel())
        self.assertTrue(horizon.axes[4].get_ylabel())
        for index, label in enumerate(traces):
            lines = horizon.axes[index].lines
            self.assertEqual(len(lines), 2 + int(references.get(label) is not None))
            if references.get(label) is not None:
                self.assertEqual(lines[-1].get_linestyle(), '--')
                np.testing.assert_array_equal(lines[-1].get_ydata(), [references[label]] * 2)
        for figure in figures.values():
            self.assertEqual(len(figure.legends), 1)
            self.assertTrue(all(ax.get_legend() is None for ax in figure.axes))
            left = min(ax.get_position().x0 for ax in figure.axes)
            right = max(ax.get_position().x1 for ax in figure.axes)
            self.assertAlmostEqual(figure._supxlabel.get_position()[0], (left + right) / 2)
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            renderer = canvas.get_renderer()
            legend_bottom = figure.legends[0].get_window_extent(renderer).y0
            self.assertGreater(legend_bottom, max(ax.get_tightbbox(renderer).y1 for ax in figure.axes))
            self.assertLess(figure._supxlabel.get_window_extent(renderer).y1,
                            min(ax.get_tightbbox(renderer).y0 for ax in figure.axes))

    def test_single_trace_has_no_title_but_single_group_keeps_label(self):
        _, single = self.capture(recorded_fixture(), min_segment=2)
        self.assertTrue(all(not ax.get_title() for fig in single.values() for ax in fig.axes))
        _, group = self.capture({'Seed 17': recorded_fixture()}, min_segment=2)
        self.assertEqual(group['query_key'].axes[0].get_title(), 'Seed 17')
        self.assertEqual(group['horizon'].axes[0].get_title(), 'Seed 17')

    def test_final_fitted_change_is_on_signal_panel_only(self):
        trace = recorded_fixture()
        _, figures = self.capture(trace, min_segment=2, grokking_times=1500)
        for name, family in [('query_key', 'qk'), ('key_key', 'kk')]:
            loss, signal = figures[name].axes
            self.assertFalse(any(line.get_color() == '#765071' for line in loss.lines))
            change_lines = [line for line in signal.lines if line.get_color() == '#765071']
            self.assertEqual(len(change_lines), 1)
            fitted = fit_change_point(trace['step'], trace[family], min_segment=2)
            np.testing.assert_array_equal(change_lines[0].get_xdata(), [fitted.time] * 2)
            self.assertEqual(change_lines[0].get_linestyle(), '--')
            self.assertIn('Estimated Change Time', [item.get_text() for item in figures[name].legends[0].texts])

    def test_all_invalid_fits_keep_recorded_step_range_and_single_step_is_supported(self):
        trace = recorded_fixture()
        for values in (np.ones(31), np.full(31, np.nan)):
            trace['qk'], trace['kk'] = values.copy(), values.copy()
            _, figures = self.capture(trace)
            horizon = figures['horizon'].axes[0]
            self.assertEqual(horizon.get_xlim(), (0, 3000))
            self.assertTrue(all(np.isnan(line.get_ydata()).all() for line in horizon.lines))
            self.assertIn('No Valid Change-Time Estimate', [item.get_text() for item in horizon.texts])
        for step in (0, 700):
            one = {'step': [step], 'qk': [None], 'kk': [0], 'train_loss': [1], 'test_loss': [1]}
            _, figures = self.capture(one)
            for figure in figures.values():
                for ax in figure.axes:
                    low, high = ax.get_xlim()
                    self.assertLess(low, high)
                    self.assertLessEqual(low, step)
                    self.assertGreaterEqual(high, step)

    def test_accuracy_reference_requires_confirmed_contiguous_records(self):
        trace = recorded_fixture(8)
        trace['test_accuracy'] = [0, .95, .95, None, .95, .95, .95, .95]
        _, figures = self.capture(trace, min_segment=2)
        np.testing.assert_array_equal(figures['horizon'].axes[0].lines[-1].get_ydata(), [400, 400])
        # The only remaining high block has two observations, so no reference.
        trace['test_accuracy'] = [0, .95, .95, None, .1, .1, .95, .95]
        _, unconfirmed = self.capture(trace, min_segment=2)
        self.assertEqual(len(unconfirmed['horizon'].axes[0].lines), 2)
        self.assertNotIn(r'$T_g$', [item.get_text() for item in unconfirmed['horizon'].legends[0].texts])
        # Even threshold zero cannot use a missing accuracy as confirmation.
        trace['test_accuracy'] = [0, 0, None, 0, 0, None, 0, 0]
        _, threshold_zero = self.capture(trace, min_segment=2, accuracy_threshold=0)
        self.assertEqual(len(threshold_zero['horizon'].axes[0].lines), 2)

    def test_reference_never_inferred_from_loss_and_explicit_reference_is_used(self):
        trace = recorded_fixture()
        trace['train_loss'][:] = 0
        trace['test_loss'][:] = 0
        _, no_accuracy = self.capture(trace, min_segment=2)
        self.assertEqual(len(no_accuracy['horizon'].axes[0].lines), 2)
        _, explicit = self.capture(trace, min_segment=2, grokking_times=1200)
        np.testing.assert_array_equal(explicit['horizon'].axes[0].lines[-1].get_ydata(), [1200, 1200])

    def test_style_weights_colors_and_global_settings(self):
        with matplotlib.rc_context({'font.family': ['DejaVu Serif'], 'font.weight': 'bold',
                                    'axes.titleweight': 'bold', 'axes.labelweight': 'bold'}):
            before = dict(matplotlib.rcParams)
            _, figures = self.capture({'Seed 0': recorded_fixture()}, min_segment=2)
            self.assertEqual(dict(matplotlib.rcParams), before)
            train, test = figures['query_key'].axes[0].lines
            self.assertEqual((train.get_color(), test.get_color()), ('#B59ECD', '#7855A0'))
            self.assertGreater(train.get_linewidth(), test.get_linewidth())
            self.assertLess(train.get_zorder(), test.get_zorder())
            self.assertTrue(all(line.get_linestyle() == '-' for line in (train, test)))
            self.assertEqual(figures['query_key'].axes[1].lines[0].get_color(), '#4B7F9B')
            horizon_lines = figures['horizon'].axes[0].lines
            self.assertNotEqual(horizon_lines[0].get_color(), horizon_lines[1].get_color())
            self.assertTrue(all(line.get_linestyle() == '-' for line in horizon_lines))
            for figure in figures.values():
                for ax in figure.axes:
                    for item in (ax.title, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()):
                        self.assertEqual(item.get_fontweight(), 'normal')
                        self.assertEqual(item.get_fontfamily(), ['DejaVu Serif'])

    def test_existing_plot_trace_interface_remains_available(self):
        trace = recorded_fixture()
        trace['train_accuracy'] = np.linspace(0, 1, 31)
        trace['test_accuracy'] = np.linspace(0, 1, 31)
        report = {'qk': {'valid': True, 'time': 1000}, 'kk': {'valid': False}}
        figure = plot_trace(trace, report, reference_time=1500)
        self.assertEqual(len(figure.axes), 3)
        self.assertEqual(figure.axes[0].get_ylabel(), 'Accuracy')
        self.assertEqual(figure.axes[-1].get_xlabel(), 'Training Steps')


if __name__ == '__main__':
    unittest.main()
