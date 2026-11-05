"""Portable checks against all sixteen archived original arithmetic runs."""
import hashlib
from importlib.resources import files
import io
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from grokking_etoc.benchmarks import load_paper_runs
from grokking_etoc.change_points import fit_change_point, sustained_accuracy_time


FIELDS = (
    "step", "kk", "qk", "train_accuracy", "test_accuracy", "train_ce", "test_ce"
)


class PaperBenchmarkTests(unittest.TestCase):
    def test_packaged_checksum_and_nonobject_arrays(self):
        data = files("grokking_etoc").joinpath("data")
        blob = data.joinpath("paper_benchmark.npz").read_bytes()
        provenance_text = data.joinpath("paper_benchmark_provenance.json").read_text(
            encoding="utf-8"
        )
        provenance = json.loads(provenance_text)
        fixture = provenance["fixtures"]["paper_benchmark.npz"]
        self.assertEqual(hashlib.sha256(blob).hexdigest(), fixture["sha256"])
        self.assertEqual(len(blob), fixture["size_bytes"])
        self.assertEqual(fixture["runs"], 16)
        self.assertEqual(fixture["records_per_run"], 201)
        self.assertNotRegex(provenance_text, r"[A-Za-z]:[\\/]")
        with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
            for key in archive.files:
                self.assertFalse(archive[key].dtype.hasobject, key)
            for field in FIELDS:
                self.assertEqual(archive[field].shape, (16, 201), field)

    def test_shapes_identifiers_and_missing_startup(self):
        runs = load_paper_runs()
        self.assertEqual(len(runs), 16)
        self.assertEqual(
            {(r["task"], r["seed"]) for r in runs},
            {(task, seed) for task in ("addition", "multiplication") for seed in range(8)},
        )
        for run in runs:
            with self.subTest(task=run["task"], seed=run["seed"]):
                self.assertIs(type(run["task"]), str)
                self.assertIs(type(run["seed"]), int)
                self.assertEqual(set(run), {"task", "seed", "expected", *FIELDS})
                np.testing.assert_array_equal(run["step"], np.arange(0, 20001, 100))
                self.assertEqual(run["step"].dtype, np.dtype("int64"))
                for field in FIELDS[1:]:
                    self.assertEqual(run[field].shape, (201,), field)
                    self.assertEqual(run[field].dtype, np.dtype("float64"), field)
                    finite_part = run[field][1:] if field == "qk" else run[field]
                    self.assertTrue(np.isfinite(finite_part).all(), field)
                    self.assertTrue((finite_part >= 0).all(), field)
                self.assertTrue(np.isnan(run["qk"][0]))
                for field in ("train_accuracy", "test_accuracy"):
                    self.assertTrue((run[field] <= 1).all(), field)
                self.assertEqual(set(run["expected"]), {"10000", "20000"})
                for expected in run["expected"].values():
                    for field in ("kk_time", "qk_time", "grokking_time"):
                        self.assertIs(type(expected[field]), int)
                    self.assertIs(type(expected["inside_interval"]), bool)

    def test_all_64_original_change_times_and_32_accuracy_references(self):
        comparisons = 0
        for run in load_paper_runs():
            for horizon in (10000, 20000):
                with self.subTest(task=run["task"], seed=run["seed"], horizon=horizon):
                    expected = run["expected"][str(horizon)]
                    for family in ("kk", "qk"):
                        fitted = fit_change_point(
                            run["step"], run[family], observed_at=horizon
                        )
                        self.assertTrue(fitted.valid, family)
                        self.assertEqual(fitted.time, expected[family + "_time"], family)
                        comparisons += 1
                    mask = run["step"] <= horizon
                    reference = sustained_accuracy_time(
                        run["step"][mask], run["test_accuracy"][mask]
                    )
                    self.assertEqual(reference["time"], expected["grokking_time"])
        self.assertEqual(comparisons, 64)

    def test_original_strict_brackets(self):
        totals = {}
        by_task = {}
        for horizon in (10000, 20000):
            totals[horizon] = 0
            by_task[horizon] = {"addition": 0, "multiplication": 0}
            for run in load_paper_runs():
                expected = run["expected"][str(horizon)]
                inside = expected["kk_time"] < expected["grokking_time"] < expected["qk_time"]
                self.assertEqual(inside, expected["inside_interval"])
                totals[horizon] += inside
                by_task[horizon][run["task"]] += inside
                if horizon == 10000 and not inside:
                    self.assertEqual((run["task"], run["seed"]), ("addition", 4))
                    self.assertEqual(
                        (expected["kk_time"], expected["grokking_time"], expected["qk_time"]),
                        (2700, 1900, 2500),
                    )
        self.assertEqual(totals, {10000: 15, 20000: 10})
        self.assertEqual(by_task[10000], {"addition": 7, "multiplication": 8})
        self.assertEqual(by_task[20000], {"addition": 4, "multiplication": 6})

    def test_returned_arrays_and_expected_are_independent(self):
        runs = load_paper_runs()
        pristine = load_paper_runs()
        for i, run in enumerate(runs):
            for field in FIELDS:
                self.assertTrue(run[field].flags.owndata, field)
                self.assertFalse(np.shares_memory(run[field], pristine[i][field]), field)
                for other in runs[i + 1:]:
                    self.assertFalse(np.shares_memory(run[field], other[field]), field)
        for field in FIELDS:
            runs[0][field][:] = -1
        runs[0]["expected"]["10000"]["kk_time"] = -1
        reloaded = load_paper_runs()
        for i, run in enumerate(reloaded):
            for field in FIELDS:
                np.testing.assert_array_equal(run[field], pristine[i][field])
                if i:
                    np.testing.assert_array_equal(runs[i][field], pristine[i][field])
            self.assertEqual(run["expected"], pristine[i]["expected"])

    def test_corrupt_data_is_rejected_before_numpy_loading(self):
        data = files("grokking_etoc").joinpath("data")
        bad_blob = Mock()
        bad_blob.read_bytes.return_value = b"corrupted benchmark"
        resources = Mock()
        resources.joinpath.side_effect = lambda name: (
            bad_blob if name == "paper_benchmark.npz" else data.joinpath(name)
        )
        package = Mock()
        package.joinpath.return_value = resources
        with patch("grokking_etoc.benchmarks.files", return_value=package):
            with patch("grokking_etoc.benchmarks.np.load") as loader:
                with self.assertRaisesRegex(ValueError, "provenance checksum"):
                    load_paper_runs()
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
