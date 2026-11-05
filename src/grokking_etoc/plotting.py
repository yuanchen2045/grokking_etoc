"""Optional plotting; imports matplotlib only when called."""
import numpy as np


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
