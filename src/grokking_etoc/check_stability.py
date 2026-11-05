"""Check stable KK/QK localization on saved runs, without a fixed horizon.

Run: python -m grokking_etoc.check_stability
"""
import argparse
import csv
import json
from pathlib import Path
from . import __version__
from .benchmarks import load_paper_runs
from .stability import StabilityConfig
from .stable_localization import locate_stable_grokking


def check_stability(config=None, *, until=None):
    runs = []
    for trace in load_paper_runs():
        report = locate_stable_grokking(
            trace['step'],trace['kk'],trace['qk'],config=config,until=until,
            test_accuracy=trace['test_accuracy'],
        )
        runs.append({'task':trace['task'],'seed':trace['seed'],'report':report})
    def summarize(group):
        out = {'runs':len(group),'with_confirmation':sum(r['report']['first'] is not None for r in group),
               'first_later_closed':sum(bool(r['report']['first'] and r['report']['first']['closed_at'] is not None) for r in group)}
        for key in ('first','current'):
            out[key] = {status:sum(r['report'][key] is not None and r['report'][key]['status']==status for r in group)
                        for status in ('inside','outside','unresolved')}
            out[key]['unavailable'] = sum(r['report'][key] is None for r in group)
        out['first_reference_known_at_confirmation'] = sum(
            bool(r['report']['first'] and r['report']['first']['at_confirmation']['status']!='unresolved') for r in group)
        out['runs_with_any_inside_episode'] = sum(
            any(e['status']=='inside' for e in r['report']['episodes']) for r in group)
        out['episode_count'] = sum(len(r['report']['episodes']) for r in group)
        out['inside_episodes'] = sum(e['status']=='inside' for r in group for e in r['report']['episodes'])
        return out
    return {'analysis':'stable_localization','version':__version__,'config':runs[0]['report']['config'],
            'until':until,'selection_uses_reference':False,'prediction_enabled':False,
            'summary':summarize(runs),'by_task':{
                task:summarize([r for r in runs if r['task']==task]) for task in ('addition','multiplication')},
            'runs':runs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window',type=int,default=StabilityConfig().window,
                        help='Consecutive observations for stability (default: %(default)s)')
    parser.add_argument('--tolerance-intervals',type=float,default=2.)
    parser.add_argument('--tolerance-steps',type=float)
    parser.add_argument('--until',type=int,help='Optional cutoff; default follows all available observations')
    parser.add_argument('--output',type=Path,default=Path('artifacts'))
    args = parser.parse_args(argv)
    try:
        config = StabilityConfig(window=args.window,tolerance_intervals=args.tolerance_intervals,
                                 tolerance_steps=args.tolerance_steps)
        result = check_stability(config,until=args.until)
    except (ValueError,TypeError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True,exist_ok=True)
    name = f'paper_stability_w{args.window}'
    if args.until is not None:
        name += f'_until{args.until}'
    (args.output/f'{name}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    fields = ['task','seed','observed_at','first_confirmed_at','first_kk','tg','first_qk',
              'first_membership_now','membership_at_confirmation','first_closed_at',
              'episode_count','current_kk','current_qk','current_membership','any_inside_episode']
    with (args.output/f'{name}.csv').open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        print(f"{'Task':<16} {'Seed':>4} {'Confirmed':>10} {'KK':>7} {'Tg':>7} {'QK':>7}  First / Current")
        for row in result['runs']:
            r = row['report']; first, current = r['first'],r['current']
            item = {'task':row['task'],'seed':row['seed'],'observed_at':r['observed_at'],
                    'first_confirmed_at':first['confirmed_at'] if first else None,
                    'first_kk':first['interval'][0] if first else None,
                    'tg':r['reference']['time'],'first_qk':first['interval'][1] if first else None,
                    'first_membership_now':first['status'] if first else 'unavailable',
                    'membership_at_confirmation':first['at_confirmation']['status'] if first else 'unavailable',
                    'first_closed_at':first['closed_at'] if first else None,'episode_count':len(r['episodes']),
                    'current_kk':current['interval'][0] if current else None,
                    'current_qk':current['interval'][1] if current else None,
                    'current_membership':current['status'] if current else 'unavailable',
                    'any_inside_episode':any(e['status']=='inside' for e in r['episodes'])}
            writer.writerow(item)
            show = lambda v:'-' if v is None else str(v)
            print(f"{row['task']:<16} {row['seed']:>4} {show(item['first_confirmed_at']):>10} "
                  f"{show(item['first_kk']):>7} {show(item['tg']):>7} {show(item['first_qk']):>7}  "
                  f"{item['first_membership_now']} / {item['current_membership']}")
    print('\n'+json.dumps(result['summary'],indent=2))
    print(f"Saved {args.output/name}.csv and .json")
    return result


if __name__ == '__main__':
    main()
