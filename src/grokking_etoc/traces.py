"""Read recorded measurements for analysis and plotting."""
from collections.abc import Mapping
from pathlib import Path
import csv
import json
import numbers

import numpy as np

from .change_points import _steps


METRIC_NAMES = ("train_loss", "test_loss", "train_accuracy", "test_accuracy")
TRACE_NAMES = ("qk", "kk", *METRIC_NAMES, "train_ce", "test_ce")


def _validate_metrics(metrics):
    if metrics is None:
        return {}
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping of loss/accuracy names to scalars")
    unknown = set(metrics) - set(METRIC_NAMES)
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}; use {METRIC_NAMES}")
    result = {}
    for name, value in metrics.items():
        if value is None:
            result[name] = None
            continue
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value)):
            raise ValueError(f"{name} must be a finite real scalar or None")
        if name.endswith("accuracy") and not 0 <= value <= 1:
            raise ValueError(f"{name} must be a fraction in [0, 1]")
        result[name] = float(value)
    return result


def trace_from_records(records):
    """Convert scalar rows to independent arrays, preserving missing samples."""
    records = list(records)
    if any(not isinstance(row, Mapping) or "step" not in row for row in records):
        raise ValueError("Each record must be a mapping with a step")
    steps = [row["step"] for row in records]
    # CSV step fields are strings; parse them without rounding fractional steps.
    if any(isinstance(value, str) for value in steps):
        try:
            steps = [int(value) if isinstance(value, str) else value for value in steps]
        except (TypeError, ValueError) as exc:
            raise ValueError("step fields must be integer training steps") from exc
    result = {"step": _steps(steps)}
    for name in TRACE_NAMES:
        if (not records and name in ("qk", "kk")) or any(name in row for row in records):
            result[name] = np.array([
                np.nan if row.get(name) in (None, "") else row[name]
                for row in records
            ], dtype=float)
    return result


def load_trace(path):
    """Load a monitor JSON, metrics CSV, or NPZ of aligned trace arrays.

    JSON accepts ``{"records": [...]}`` or a list of rows. CSV columns use
    step, kk, qk, train_loss, test_loss and optional accuracies; train_ce and
    test_ce from the paper examples also work. NPZ loads without pickle.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return trace_from_records(csv.DictReader(handle))
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("JSON must contain a records list")
        return trace_from_records(records)
    raise ValueError("Use a monitor .json, metrics .csv, or trace .npz file")
