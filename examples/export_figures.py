"""Export Loss-QK, Loss-KK and Horizon PDFs from recorded runs.

Examples:
    python examples/export_figures.py --task addition --output artifacts/addition
    python examples/export_figures.py artifacts/monitor.json --output artifacts/figures
"""
import argparse
from pathlib import Path

from grokking_etoc import export_figures, load_trace
from grokking_etoc.benchmarks import load_paper_runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--task", choices=["addition", "multiplication", "copy"])
    parser.add_argument("--labels", nargs="+", help="One panel title per input file")
    parser.add_argument("--output", type=Path, default=Path("artifacts/figures"))
    parser.add_argument("--min-segment", type=int, default=10)
    parser.add_argument("--accuracy-cadence", type=int, default=100)
    parser.add_argument("--curve-horizon", type=int,
                        help="Loss/ETOC cutoff (paper tasks: 10000; input files: full history)")
    parser.add_argument("--png", action="store_true", help="Also save PNG previews")
    args = parser.parse_args(argv)
    if bool(args.files) == bool(args.task):
        parser.error("Provide input files or --task for bundled measured runs")
    if args.labels and (not args.files or len(args.labels) != len(args.files)):
        parser.error("--labels requires one title per input file")
    if args.files:
        labels = args.labels or [
            path.parent.name if path.stem in ("metrics", "monitor") else path.stem
            for path in args.files
        ]
        if len(labels) != len(set(labels)):
            parser.error("Panel titles repeat; provide distinct --labels")
        traces = {label: load_trace(path) for label, path in zip(labels, args.files)}
    else:
        traces = {f"Seed {run['seed']}": run for run in load_paper_runs(include_controls=True)
                  if run["task"] == args.task}
    paths = export_figures(
        traces, args.output, min_segment=args.min_segment,
        accuracy_cadence=args.accuracy_cadence, png=args.png,
        curve_horizon=args.curve_horizon if args.curve_horizon is not None else (10000 if args.task else None),
    )
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")
    return paths


if __name__ == "__main__":
    main()
