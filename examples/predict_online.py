"""Replay a saved KK stream with the public online predictor; no training required."""
import argparse
import json
from pathlib import Path

from grokking_etoc import OnlineGrokkingPredictor, PredictionConfig
from grokking_etoc.benchmarks import load_prediction_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['addition', 'multiplication', 'copy'], default='addition')
    parser.add_argument('--seed', type=int, default=12, help='A seed in the paper online cohort (default: 12)')
    parser.add_argument('--until', type=int, help='Last available step to replay; defaults to the full saved run')
    parser.add_argument('--burn-in-intervals', type=int, default=10)
    parser.add_argument('--horizon-intervals', type=int, default=20)
    parser.add_argument('--output', type=Path, default=Path('artifacts/online_prediction.json'))
    args = parser.parse_args()
    trace = next((r for r in load_prediction_runs() if r['task'] == args.task and r['seed'] == args.seed), None)
    if trace is None:
        parser.error('Paper seeds are 12–19 for addition/multiplication and 12–15 for copy')
    if args.until is not None and not int(trace['step'][0]) <= args.until <= int(trace['step'][-1]):
        parser.error('--until must fall within the saved run')
    try:
        config = PredictionConfig(burn_in_intervals=args.burn_in_intervals, horizon=args.horizon_intervals)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    predictor = OnlineGrokkingPredictor(config)
    history = []
    for step, kk in zip(trace['step'], trace['kk']):
        if args.until is not None and step > args.until:
            break
        state = predictor.update(int(step), float(kk))
        history.append({'step': int(step), 'kk': float(kk), 'status': state['status'],
                        'score': state['score'], 'new_warning': state['new_warning']})
    report = predictor.report()
    result = {'task': args.task, 'seed': args.seed, 'source': 'paper_online_prediction',
              'prediction': report, 'history': history}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'task': args.task, 'observed_at': report['observed_at'],
                      'status': report['status'], 'warning': report['warning'],
                      'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
