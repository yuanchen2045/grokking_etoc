"""Optional plotting; imports matplotlib only when called."""
from collections.abc import Mapping
import numbers
from pathlib import Path

import numpy as np

from .change_points import _steps, fit_change_point, sustained_accuracy_time


_TRAIN = '#B59ECD'
_TEST = '#7855A0'
_ETOC = '#4B7F9B'
_QK_CHANGE = '#376B47'
_KK_CHANGE = '#91B68A'
_REFERENCE = '#5F6872'
_FINAL_CHANGE = '#765071'


def _series(values, steps, name):
    """Validate without dropping missing observations or casting complex data."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a one-dimensional real array') from exc
    if raw.ndim != 1 or raw.shape != steps.shape:
        raise ValueError(f'{name} and step must be one-dimensional arrays of equal length')
    if np.iscomplexobj(raw):
        raise ValueError(f'{name} must contain real values, not complex values')
    if raw.dtype.kind == 'O':
        if any(value is not None and not isinstance(value, numbers.Real) for value in raw):
            raise ValueError(f'{name} must contain real values or None/NaN')
    elif raw.dtype.kind not in 'biuf':
        raise ValueError(f'{name} must contain real values or None/NaN')
    try:
        data = raw.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must contain finite real values or None/NaN') from exc
    if np.isinf(data).any():
        raise ValueError(f'{name} contains infinity')
    return data


def _trace_data(trace, label, loss_scale):
    if not isinstance(trace, Mapping):
        raise ValueError(f'trace {label!r} must be a mapping of recorded arrays')
    for name in ('step', 'qk', 'kk'):
        if name not in trace:
            raise ValueError(f'trace {label!r} is missing {name!r}')
    steps = _steps(trace['step'])
    if not steps.size:
        raise ValueError(f'trace {label!r} must contain at least one recorded step')
    data = {'step': steps}
    for name in ('qk', 'kk', 'train_loss', 'test_loss', 'train_accuracy', 'test_accuracy'):
        source = name
        if name.endswith('_loss') and name not in trace:
            source = name.replace('_loss', '_ce')
        if source not in trace:
            if name.endswith('_accuracy'):
                continue
            raise ValueError(f'trace {label!r} is missing {name!r} (or {source!r})')
        values = _series(trace[source], steps, f'trace {label!r} {source}')
        if name.endswith('_accuracy') and np.any((values < 0) | (values > 1)):
            raise ValueError(f'trace {label!r} {source} must contain fractions in [0, 1]')
        data[name] = values
    losses = np.concatenate((data['train_loss'], data['test_loss']))
    finite_losses = losses[np.isfinite(losses)]
    if loss_scale == 'log' and np.any(finite_losses <= 0):
        raise ValueError(f'trace {label!r}: log loss scale requires positive finite losses')
    data['loss_scale'] = (
        'log' if finite_losses.size and np.all(finite_losses > 0) else 'linear'
    ) if loss_scale == 'auto' else loss_scale
    return data


def _confirmed_reference(data, *, threshold, count, cadence):
    """Use the existing reference rule; a missing accuracy breaks confirmation."""
    if 'test_accuracy' not in data:
        return None
    accuracy = data['test_accuracy']
    finite = np.isfinite(accuracy)
    edges = np.diff(np.r_[False, finite, False].astype(np.int8))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        reference = sustained_accuracy_time(
            data['step'][start:stop], accuracy[start:stop],
            threshold=threshold, count=count, cadence=cadence,
        )
        if reference['confirmed_at'] is not None:
            return reference['time']
    return None


def _explicit_reference(value, label):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f'grokking time for {label!r} must be a real number or None')
    if np.isnan(value):
        return None
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'grokking time for {label!r} must be finite and nonnegative')
    return float(value)


def _prefix_change_times(data, *, min_segment):
    """Original two-mean fits at every recorded prefix, including ties/boundaries."""
    steps = data['step']
    changes = {}
    for family in ('qk', 'kk'):
        times = np.full(steps.size, np.nan)
        for end in range(1, steps.size + 1):
            result = fit_change_point(steps[:end], data[family][:end], min_segment=min_segment)
            if result.valid:
                times[end - 1] = result.time
        changes[family] = times
    return changes


def _style_axes(ax, *, multi=False):
    ax.set_facecolor('white')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=_REFERENCE, alpha=.16, lw=.7, linestyle='-')
    ax.tick_params(axis='both', labelsize=16 if multi else 13)
    for text in [ax.title, ax.xaxis.label, ax.yaxis.label,
                 *ax.get_xticklabels(), *ax.get_yticklabels(),
                 ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]:
        text.set_fontweight('normal')


def _legend_columns(width, handles):
    return min(len(handles), max(2, int(width / 2.3)))


def _shared_legend(fig, handles, *, fontsize=14):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .99),
               ncol=_legend_columns(fig.get_figwidth(), handles), frameon=False,
               prop={'size': fontsize, 'weight': 'normal'})


def _step_tick(value, _position):
    return f'{value / 1000:g}k' if abs(value) >= 1000 else f'{value:g}'


def _step_limits(steps):
    first, last = float(steps[0]), float(steps[-1])
    if first != last:
        return first, last
    padding = max(1, abs(first) * .05)
    return max(0, first - padding), last + padding


def _loss_signal_figure(runs, family, *, columns):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ncols = min(columns, 4, len(runs))
    multi = ncols > 1
    groups = (len(runs) + ncols - 1) // ncols
    width = max(7.2, 3.6 * ncols)
    height = (5.2 if multi else 5.7) * groups + 1.1
    signal_label = 'Query-Key ETOC' if family == 'qk' else 'Key-Key ETOC'
    handles = [Line2D([], [], color=_TRAIN, lw=3.7, label='Train Loss'),
               Line2D([], [], color=_TEST, lw=2.4, label='Test Loss'),
               Line2D([], [], color=_ETOC, lw=2.8, label=signal_label)]
    if any(np.isfinite(changes[family][-1]) for _, _, _, changes in runs):
        handles.append(Line2D([], [], color=_FINAL_CHANGE, ls='--', lw=1.7,
                              label='Estimated Change Time'))
    if any(reference is not None for _, _, reference, _ in runs):
        handles.append(Line2D([], [], color=_REFERENCE, ls='--', lw=1.6, label=r'$T_g$'))
    legend_columns = _legend_columns(width, handles)
    legend_rows = (len(handles) + legend_columns - 1) // legend_columns
    header = (1.25 + .4 * (legend_rows - 1)) if multi else (1.1 + .32 * (legend_rows - 1))
    fig = plt.figure(figsize=(width, height), facecolor='white')
    left, right = 1.02 / width, 1 - .45 / width
    grid = fig.add_gridspec(groups, ncols, left=left,
                           right=right, bottom=(.86 if multi else .75) / height,
                           top=1 - header / height,
                           wspace=.34, hspace=.38)
    for index, (label, data, reference, changes) in enumerate(runs):
        pair = grid[index // ncols, index % ncols].subgridspec(2, 1, hspace=.09)
        loss = fig.add_subplot(pair[0])
        signal = fig.add_subplot(pair[1], sharex=loss)
        loss.plot(data['step'], data['train_loss'], color=_TRAIN, lw=3.7,
                  linestyle='-', label='Train Loss', zorder=2)
        loss.plot(data['step'], data['test_loss'], color=_TEST, lw=2.4,
                  linestyle='-', label='Test Loss', zorder=3)
        loss.set_yscale(data['loss_scale'])
        if index % ncols == 0:
            loss.set_ylabel('Loss', fontsize=20 if multi else 16, fontweight='normal')
        loss.tick_params(labelbottom=False)
        signal.plot(data['step'], data[family], color=_ETOC, lw=2.8, linestyle='-')
        if np.isfinite(changes[family][-1]):
            signal.axvline(changes[family][-1], color=_FINAL_CHANGE, ls='--', lw=1.7)
        signal.set_xlim(_step_limits(data['step']))
        signal.xaxis.set_major_formatter(FuncFormatter(_step_tick))
        if multi:
            signal.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        if index % ncols == 0:
            signal.set_ylabel(signal_label, fontsize=20 if multi else 16, fontweight='normal')
        if label is not None:
            loss.set_title(str(label), fontsize=22 if multi else 18,
                           fontweight='normal', loc='center', pad=10)
        for ax in (loss, signal):
            if reference is not None:
                ax.axvline(reference, color=_REFERENCE, ls='--', lw=1.6, zorder=1)
            _style_axes(ax, multi=multi)
    _shared_legend(fig, handles, fontsize=18 if multi else 14)
    fig.supxlabel('Training Steps', x=(left + right) / 2, y=.15 / height,
                  fontsize=20 if multi else 16, fontweight='normal')
    return fig


def _horizon_figure(runs, *, columns):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ncols = min(columns, 4, len(runs))
    multi = ncols > 1
    rows = (len(runs) + ncols - 1) // ncols
    width = max(8.6, 3.6 * ncols)
    height = (3.15 if multi else 3.65) * rows + 1.2
    fig = plt.figure(figsize=(width, height), facecolor='white')
    left, right = 1.02 / width, 1 - .45 / width
    grid = fig.add_gridspec(rows, ncols, left=left,
                           right=right, bottom=(.86 if multi else .78) / height,
                           top=1 - (1.45 if multi else 1.1) / height,
                           wspace=.34, hspace=.4)
    for index, (label, data, reference, changes) in enumerate(runs):
        ax = fig.add_subplot(grid[index // ncols, index % ncols])
        ax.plot(data['step'], changes['kk'], color=_KK_CHANGE, lw=3.7,
                linestyle='-', label='Key-Key')
        ax.plot(data['step'], changes['qk'], color=_QK_CHANGE, lw=2.5,
                linestyle='-', label='Query-Key')
        ax.set_xlim(_step_limits(data['step']))
        if not any(np.isfinite(changes[family]).any() for family in ('qk', 'kk')):
            ax.set_ylim(0, max(1, float(data['step'][-1])))
            ax.text(.5, .55, 'No Valid Change-Time Estimate', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, fontweight='normal', color=_REFERENCE)
        if reference is not None:
            ax.axhline(reference, color=_REFERENCE, ls='--', lw=1.6)
        if index % ncols == 0:
            ax.set_ylabel('Change Time',
                          fontsize=20 if multi else 16,
                          fontweight='normal')
        ax.xaxis.set_major_formatter(FuncFormatter(_step_tick))
        ax.yaxis.set_major_formatter(FuncFormatter(_step_tick))
        if multi:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        if label is not None:
            ax.set_title(str(label), fontsize=22 if multi else 18,
                         fontweight='normal', loc='center', pad=10)
        _style_axes(ax, multi=multi)
    handles = [Line2D([], [], color=_QK_CHANGE, lw=2.5,
                      label=r'Query-Key $T^{\mathrm{QK}}$'),
               Line2D([], [], color=_KK_CHANGE, lw=3.7,
                      label=r'Key-Key $T^{\mathrm{KK}}$')]
    if any(reference is not None for _, _, reference, _ in runs):
        handles.append(Line2D([], [], color=_REFERENCE, ls='--', lw=1.6, label=r'$T_g$'))
    _shared_legend(fig, handles, fontsize=18 if multi else 14)
    fig.supxlabel('Training Steps T', x=(left + right) / 2, y=.17 / height,
                  fontsize=20 if multi else 16, fontweight='normal')
    return fig


def export_figures(traces, output_dir, *, min_segment=10, grokking_times=None,
                   accuracy_threshold=.9, accuracy_count=3, accuracy_cadence=100,
                   columns=4, loss_scale='auto', png=False, curve_horizon=None):
    """Export query_key.pdf, key_key.pdf, and horizon.pdf from recorded traces.

    ``traces`` is one mapping with step/qk/kk/train_loss/test_loss arrays, or an
    ordered mapping of panel labels to such traces. train_ce/test_ce aliases are
    accepted. None/NaN values remain gaps; steps must be increasing nonnegative
    integers. Optional accuracy arrays contain fractions in [0, 1].

    With ``grokking_times=None``, the existing sustained-accuracy rule supplies
    a reference only after confirmation in test_accuracy. Missing accuracy
    breaks confirmation. An explicit scalar supplies the single-trace reference;
    a group accepts a label-to-number/None mapping (omitted labels have no
    reference). Explicit references must lie within the trace's recorded step
    range. They are supplied by the caller, not inferred from loss. A one-entry
    group retains its supplied panel title.

    Loss scale is 'auto', 'linear', or 'log'. Auto uses log for a run only when
    it has finite loss values and every such value is positive. Explicit log
    rejects nonpositive finite losses. All inputs and original prefix fits are
    checked before any PDF is written. Valid tied/boundary fits are included;
    invalid fits are gaps. These fitted change times are not prediction horizons
    or stable-interval estimates.

    At most four columns are used. The return value maps 'query_key', 'key_key',
    and 'horizon' to PDF Paths. ``png=True`` also writes matching PNG previews.
    ``curve_horizon`` limits the loss/ETOC panels and their fitted change times;
    the horizon figure still uses the complete recorded history.
    Matplotlib is imported on call, and its global style/fonts are unchanged.
    """
    if not isinstance(traces, Mapping) or not traces:
        raise ValueError('traces must be a nonempty trace or mapping of labels to traces')
    if isinstance(columns, bool) or not isinstance(columns, numbers.Integral) or columns < 1:
        raise ValueError('columns must be a positive integer')
    if loss_scale not in ('auto', 'linear', 'log'):
        raise ValueError("loss_scale must be 'auto', 'linear', or 'log'")
    if not isinstance(png, (bool, np.bool_)):
        raise ValueError('png must be a boolean')
    if curve_horizon is not None:
        curve_horizon = int(_steps([curve_horizon])[0])
    fit_change_point([], [], min_segment=min_segment)
    if (isinstance(accuracy_threshold, (bool, np.bool_))
            or not isinstance(accuracy_threshold, numbers.Real)):
        raise ValueError('accuracy_threshold must be a real fraction in [0, 1]')
    sustained_accuracy_time([], [], threshold=accuracy_threshold,
                            count=accuracy_count, cadence=accuracy_cadence)
    single = 'step' in traces and not isinstance(traces['step'], Mapping)
    labelled = [(None, traces)] if single else list(traces.items())
    if grokking_times is not None:
        if single and isinstance(grokking_times, Mapping):
            raise ValueError('a single trace requires a scalar grokking time or None')
        if not single:
            if not isinstance(grokking_times, Mapping):
                raise ValueError('a trace group requires a mapping of grokking times')
            if any(label not in traces for label in grokking_times):
                raise ValueError('grokking_times contains an unknown trace label')
    runs = []
    for label, trace in labelled:
        data = _trace_data(trace, label, loss_scale)
        if grokking_times is None:
            reference = _confirmed_reference(data, threshold=accuracy_threshold,
                                             count=accuracy_count, cadence=accuracy_cadence)
        else:
            value = grokking_times if single else grokking_times.get(label)
            reference = _explicit_reference(value, label)
            if reference is not None and not data['step'][0] <= reference <= data['step'][-1]:
                raise ValueError(f'grokking time for {label!r} is outside the recorded step range')
        changes = _prefix_change_times(data, min_segment=min_segment)
        runs.append((label, data, reference, changes))
    curve_runs = runs
    if curve_horizon is not None:
        curve_runs = []
        for label, data, reference, changes in runs:
            mask = data['step'] <= curve_horizon
            if not np.any(mask):
                raise ValueError('curve_horizon precedes the first recorded step')
            cropped = {k: v[mask] if isinstance(v, np.ndarray) else v for k, v in data.items()}
            fitted = {k: v[mask] for k, v in changes.items()}
            if grokking_times is None:
                reference = _confirmed_reference(cropped, threshold=accuracy_threshold,
                                                 count=accuracy_count, cadence=accuracy_cadence)
            elif reference is not None and reference > cropped['step'][-1]:
                reference = None
            curve_runs.append((label, cropped, reference, fitted))
    directory = Path(output_dir)
    import matplotlib.pyplot as plt

    figures = {}
    try:
        figures['query_key'] = _loss_signal_figure(curve_runs, 'qk', columns=columns)
        figures['key_key'] = _loss_signal_figure(curve_runs, 'kk', columns=columns)
        figures['horizon'] = _horizon_figure(runs, columns=columns)
        directory.mkdir(parents=True, exist_ok=True)
        paths = {name: directory / f'{name}.pdf' for name in figures}
        for name, fig in figures.items():
            fig.savefig(paths[name], format='pdf', facecolor='white')
            if png:
                fig.savefig(directory / f'{name}.png', format='png', dpi=180, facecolor='white')
        return paths
    finally:
        for fig in figures.values():
            plt.close(fig)


def plot_trace(trace, report, *, reference_time=None):
    """Return a three-panel figure; never mutate global font/style settings."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout='constrained')
    t = np.asarray(trace['step'])
    axes[0].plot(t, trace['train_accuracy'], color='#B59ECD', lw=3.5, label='Train')
    axes[0].plot(t, trace['test_accuracy'], color='#7855A0', lw=2.2, label='Test')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_ylim(-.03, 1.06)
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, 1.3), ncol=2, frameon=False)
    for ax, family, label in zip(axes[1:], ['qk','kk'], ['Query-Key ETOC','Key-Key ETOC']):
        ax.plot(t, trace[family], color='#4B7F9B', lw=2.3)
        ax.set_ylabel(label)
        if report[family]['valid']:
            ax.axvline(report[family]['time'], color='#765071', ls='--', lw=1.7, label='Estimated Change Time')
    for ax in axes:
        if reference_time is not None:
            ax.axvline(reference_time, color='#5F6872', ls=':', lw=1.7)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    axes[-1].set_xlabel('Training Steps')
    return fig
