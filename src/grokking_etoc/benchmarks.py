"""Measured trajectories for the paper's localization and online experiments."""
from importlib.resources import files
import hashlib
import io
import json

import numpy as np


def load_paper_runs(*, include_controls=False):
    """Load the original arithmetic runs, optionally including eight copy runs.

    The default returns 16 arithmetic trajectories (eight per task). With
    ``include_controls=True``, it returns all 24 localization trajectories.

    Each run contains task, seed, step, kk, qk, train_accuracy, test_accuracy,
    train_ce, and test_ce. Arithmetic runs also have an expected mapping with keys
    "10000" and "20000", each containing kk_time, qk_time, grokking_time, and
    inside_interval (the strict KK < grokking time < QK comparison).

    Signals and metrics are the archived measurements at 201 checkpoints from
    0 through 20000. QK at step 0 is NaN because its temporal increment is
    undefined. Expected times locate changes in the full observed prefix.
    The grokking reference is the first of three consecutive test accuracies
    >= 0.9, sampled 100 steps apart. These runs reproduce the localization
    figures; ``load_prediction_runs`` supplies the online warning cohort.

    The packaged NPZ is checksum-verified and loaded without pickle. Modifying
    any returned array or mapping does not affect another run or a later load.
    """
    if not isinstance(include_controls, bool):
        raise TypeError("include_controls must be a bool")
    data = files("grokking_etoc").joinpath("data")
    name = "paper_benchmark.npz"
    blob = data.joinpath(name).read_bytes()
    provenance = json.loads(
        data.joinpath("paper_benchmark_provenance.json").read_text(encoding="utf-8")
    )
    if hashlib.sha256(blob).hexdigest() != provenance["fixtures"][name]["sha256"]:
        raise ValueError("paper benchmark data failed its provenance checksum")
    fields = (
        "step", "kk", "qk", "train_accuracy", "test_accuracy", "train_ce", "test_ce"
    )
    runs = []
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        for i, task in enumerate(archive["task"]):
            run = {"task": str(task), "seed": int(archive["seed"][i])}
            run.update({field: archive[field][i].copy() for field in fields})
            run["expected"] = {
                str(int(horizon)): {
                    "kk_time": int(archive["expected_kk_time"][i, j]),
                    "qk_time": int(archive["expected_qk_time"][i, j]),
                    "grokking_time": int(archive["expected_grokking_time"][i, j]),
                    "inside_interval": bool(archive["expected_inside_interval"][i, j]),
                }
                for j, horizon in enumerate(archive["horizons"])
            }
            runs.append(run)
    if include_controls:
        runs.extend(_load_supplement("paper_copy.npz"))
    return runs


def _load_supplement(name):
    data = files("grokking_etoc").joinpath("data")
    manifest = json.loads(data.joinpath("paper_release.json").read_text(encoding="utf-8"))
    blob = data.joinpath(name).read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest["fixtures"][name]["sha256"]:
        raise ValueError("paper data failed its provenance checksum")
    fields = ("step", "kk", "qk", "train_accuracy", "test_accuracy", "train_ce", "test_ce")
    runs = []
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        for i, task in enumerate(archive["task"]):
            run = {"task": str(task), "seed": int(archive["seed"][i])}
            run.update({field: archive[field][i].copy() for field in fields})
            if "expected_warning_time" in archive:
                run["expected"] = {
                    field: None if archive["expected_" + field][i] < 0
                    else int(archive["expected_" + field][i])
                    for field in ("warning_time", "grokking_time")
                }
            runs.append(run)
    return runs


def load_prediction_runs():
    """Load the 20 runs underlying the paper's online warning figure and table.

    Addition and multiplication use seeds 12--19; copy uses seeds 12--15.
    All runs contain measurements every 100 steps through 20,000. Copy QK
    was not measured for this experiment and remains NaN. Expected warning
    times are first actual warning issuances; a missing warning is None.
    The arithmetic Grokking reference is the first of three consecutive
    test accuracies >= 0.9. Copy runs are controls and have no Grokking label.
    """
    return _load_supplement("paper_prediction.npz")
