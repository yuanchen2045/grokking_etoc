"""Replay original seed-6 measurements without training or torch."""
import argparse
import json
from pathlib import Path
import numpy as np
from grokking_etoc import SignalMonitor, sustained_accuracy_time
from grokking_etoc.datasets import load_example


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['addition','multiplication','copy'], default='addition')
    p.add_argument('--until', type=int, default=10000)
    p.add_argument('--output', type=Path, default=Path('artifacts'))
    p.add_argument('--plot', action='store_true')
    p.add_argument('--paper-figures', action='store_true', help='Export Loss-QK, Loss-KK and Horizon PDFs')
    args = p.parse_args()
    if not 0 <= args.until <= 20000:
        p.error('--until must be between 0 and 20000')
    trace = load_example(args.task)
    mask = trace['step'] <= args.until
    trace = {key: value[mask] for key,value in trace.items()}
    monitor = SignalMonitor()
    for step, qk, kk in zip(trace['step'], trace['qk'], trace['kk']):
        monitor.observe_signals(int(step), qk=None if np.isnan(qk) else float(qk), kk=float(kk))
    report = monitor.report()
    localization = monitor.localize(test_accuracy=trace['test_accuracy'])
    reference = sustained_accuracy_time(trace['step'], trace['test_accuracy'])
    result = {'task': args.task, 'seed': 6, 'report': report,
              'accuracy_reference_for_evaluation': reference, 'localization': localization}
    print(json.dumps(result, indent=2))
    args.output.mkdir(parents=True, exist_ok=True)
    monitor.save(args.output / f'{args.task}_seed6_report.json')
    (args.output / f'{args.task}_seed6_localization.json').write_text(
        json.dumps(localization, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if args.plot:
        from grokking_etoc.plotting import plot_trace
        import matplotlib.pyplot as plt
        fig = plot_trace(trace, report, reference_time=reference['time'])
        fig.savefig(args.output / f'{args.task}_seed6.pdf')
        plt.close(fig)
    if args.paper_figures:
        from grokking_etoc import export_figures
        export_figures(trace, args.output / f'{args.task}_seed6_figures')


if __name__ == '__main__':
    main()
