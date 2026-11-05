"""Small archived trajectories for an installation/replay example."""
from importlib.resources import files
import hashlib
import io
import json
import numpy as np


def load_example(task="addition"):
    """Load real seed-6 signals, losses and accuracies (0..20000 steps).

    These fixtures replay measured signals; they are not new training runs.
    Available tasks: addition, multiplication, copy. NaN QK at step0 is an
    undefined temporal increment, not a zero measurement.
    """
    if task not in ('addition', 'multiplication', 'copy'):
        raise ValueError("task must be addition, multiplication or copy")
    data = files('grokking_etoc').joinpath('data')
    name = f'{task}_seed6.npz'
    blob = data.joinpath(name).read_bytes()
    provenance = json.loads(data.joinpath('provenance.json').read_text(encoding='utf-8'))
    if hashlib.sha256(blob).hexdigest() != provenance['fixtures'][name]['sha256']:
        raise ValueError("example data failed its provenance checksum")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}
