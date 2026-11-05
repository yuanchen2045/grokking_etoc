"""Reproduce the paper's Grokking interval check for all sixteen saved runs.

Run: python -m grokking_etoc.check_paper --horizon 10000
"""
import argparse
import csv
import json
from pathlib import Path
from . import __version__
from .benchmarks import load_paper_runs
from .localization import locate_grokking


def check_paper(horizon=10000):
    """Compute every result from signals and accuracy; compare with the archive."""
    reports, matched = [], 0
    for trace in load_paper_runs():
        report = locate_grokking(
            trace['step'], trace['kk'], trace['qk'], horizon=horizon,
            test_accuracy=trace['test_accuracy'],
        )
        expected = trace['expected'].get(str(horizon))
        archive_match = None
        if expected is not None:
            actual = {'kk_time': report['kk']['time'], 'qk_time': report['qk']['time'],
                      'grokking_time': report['grokking_time'],
                      'inside_interval': report['inside_interval']}
            archive_match = actual == expected
            if not archive_match:
                raise AssertionError(f"Archive mismatch for {trace['task']} seed {trace['seed']}: {actual} != {expected}")
            matched += 1
        reports.append({'task': trace['task'], 'seed': trace['seed'],
                        'archive_match': archive_match, 'report': report})
    by_task = {}
    for task in sorted({r['task'] for r in reports}):
        group = [r for r in reports if r['task'] == task]
        by_task[task] = {'runs': len(group), **{
            status: sum(r['report']['status'] == status for r in group)
            for status in ('inside', 'outside', 'unresolved')
        }}
    return {
        'analysis': 'localization', 'version': __version__, 'horizon': horizon,
        'comparison': 'KK change time < Grokking reference < QK change time',
        'prediction_enabled': False,
        'reference_rule': {'threshold': .9, 'consecutive_observations': 3, 'cadence_steps': 100},
        'summary': {'runs': len(reports), **{
            status: sum(r['report']['status'] == status for r in reports)
            for status in ('inside', 'outside', 'unresolved')
        }, 'archive_matches': matched, 'by_task': by_task},
        'runs': reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=Path('artifacts'))
    args = parser.parse_args(argv)
    if not 0 <= args.horizon <= 20000:
        parser.error('--horizon must lie between 0 and 20000')
    result = check_paper(args.horizon)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output/f'paper_localization_{args.horizon}'
    json_path, csv_path = stem.with_suffix('.json'), stem.with_suffix('.csv')
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    fields = ['task','seed','horizon','observed_at','kk_change_time','grokking_time',
              'qk_change_time','inside_interval','status','reason','archive_match']
    with csv_path.open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        print(f"{'Task':<16} {'Seed':>4} {'KK':>7} {'Tg':>7} {'QK':>7}  Result")
        for run in result['runs']:
            r = run['report']
            row = {'task':run['task'],'seed':run['seed'],'horizon':r['horizon'],
                   'observed_at':r['observed_at'],'kk_change_time':r['kk']['time'],
                   'grokking_time':r['grokking_time'],'qk_change_time':r['qk']['time'],
                   'inside_interval':r['inside_interval'],'status':r['status'],
                   'reason':r['reason'],'archive_match':run['archive_match']}
            writer.writerow(row)
            show = lambda x: '-' if x is None else str(x)
            print(f"{run['task']:<16} {run['seed']:>4} {show(r['kk']['time']):>7} "
                  f"{show(r['grokking_time']):>7} {show(r['qk']['time']):>7}  {r['status']}")
    s = result['summary']
    print(f"\nHorizon {args.horizon}: {s['inside']}/{s['runs']} inside; "
          f"{s['outside']} outside; {s['unresolved']} unresolved.")
    print(f"Saved {json_path}\nSaved {csv_path}")
    return result


if __name__ == '__main__':
    main()
