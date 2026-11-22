"""Reproduce the paper's online warning table from its 20 recorded runs.

Run: python -m grokking_etoc.check_prediction --output artifacts/prediction
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

from .benchmarks import load_prediction_runs
from .change_points import sustained_accuracy_time
from .prediction import OnlineGrokkingPredictor, PredictionConfig


def check_prediction():
    """Replay only KK prefixes; use test accuracy after replay for scoring."""
    rows = []
    for run in load_prediction_runs():
        predictor = OnlineGrokkingPredictor()
        for step, kk in zip(run["step"], run["kk"]):
            predictor.update(int(step), float(kk))
        warning = predictor.report()["warning"]
        tw = warning["issued_at"] if warning else None
        expires = warning["expires_at"] if warning else None
        control = run["task"] == "copy"
        tg = None if control else sustained_accuracy_time(
            run["step"], run["test_accuracy"], threshold=.9, count=3, cadence=100
        )["time"]
        actual = {"warning_time": tw, "grokking_time": tg}
        if actual != run["expected"]:
            raise AssertionError(f"Archive mismatch for {run['task']} seed {run['seed']}: {actual}")
        lead = tg - tw if tg is not None and tw is not None else None
        if control:
            outcome = "false_warning" if tw is not None else "no_warning"
        elif tg is None:
            outcome = "no_observed_grokking"
        elif tw is None:
            outcome = "missed"
        elif lead <= 0:
            outcome = "late"
        elif tg <= expires:
            outcome = "success"
        else:
            outcome = "too_early"
        rows.append(dict(task=run["task"], seed=run["seed"], modulus=113,
                         warning_time=tw, grokking_time=tg, expires_at=expires,
                         steps_before_grokking=lead, outcome=outcome))
    summary = []
    for task in ("addition", "multiplication", "arithmetic_total", "copy"):
        group = [r for r in rows if (r["task"] != "copy" if task == "arithmetic_total" else r["task"] == task)]
        leads = [r["steps_before_grokking"] for r in group if r["outcome"] == "success"]
        control = task == "copy"
        false_warnings = sum(r["outcome"] == "false_warning" for r in group) if control else None
        summary.append(dict(task=task, runs=len(group),
                            successes=None if control else len(leads),
                            success_rate=None if control else len(leads) / len(group),
                            false_warnings=false_warnings,
                            false_warning_rate=false_warnings / len(group) if control else None,
                            median_steps=median(leads) if leads else None,
                            shortest_steps=min(leads) if leads else None,
                            longest_steps=max(leads) if leads else None))
    return dict(cohort="paper_online_prediction", config=asdict(PredictionConfig()),
                window_steps=2000, cadence_steps=100,
                success_rule="0 < T_g - T_w <= 2000",
                reference_rule={"threshold": .9, "consecutive_observations": 3,
                                "timestamp": "first of the three qualifying observations"},
                summary=summary, runs=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/prediction"))
    args = parser.parse_args(argv)
    result = check_prediction()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "paper_prediction.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, rows in (("paper_prediction_runs.csv", result["runs"]),
                       ("paper_prediction_summary.csv", result["summary"])):
        with (args.output / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in result["summary"]:
        count = row["false_warnings"] if row["task"] == "copy" else row["successes"]
        label = "false warnings" if row["task"] == "copy" else "successful warnings"
        print(f"{row['task']}: {count}/{row['runs']} {label}")
    print(f"Saved table and per-run results to {args.output.resolve()}")
    return result


if __name__ == "__main__":
    main()
