"""The sixteen archived arithmetic runs used for paper localization checks."""
from importlib.resources import files
import hashlib
import io
import json

import numpy as np


def load_paper_runs():
    """Return independent copies of the 16 original arithmetic trajectories.

    Each run contains task, seed, step, kk, qk, train_accuracy, test_accuracy,
    train_ce, test_ce, and expected. The expected mapping has JSON string keys
    "10000" and "20000", each containing kk_time, qk_time, grokking_time, and
    inside_interval (the strict KK < grokking time < QK comparison).

    Signals and metrics are the archived measurements at 201 checkpoints from
    0 through 20000. QK at step 0 is NaN because its temporal increment is
    undefined. Expected times are full-prefix fit locations, not alert times.
    The grokking reference is the first of three consecutive test accuracies
    >= 0.9, sampled 100 steps apart. These familiar runs are replay fixtures,
    not an independent evaluation of predictive performance.

    The packaged NPZ is checksum-verified and loaded without pickle. Modifying
    any returned array or mapping does not affect another run or a later load.
    """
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
    return runs
