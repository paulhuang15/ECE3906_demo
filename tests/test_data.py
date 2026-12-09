"""Guard independent split identity, causal windows and exported physical input."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class DatasetIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = read_json("dataset_manifest.json")
        cls.records_document = read_json("records.json")
        cls.records = {item["run_id"]: item for item in cls.records_document["records"]}
        cls.windows = read_json("window_manifest.json")["windows"]
        cls.original = {item["id"]: item for item in read_json("split_manifest.json")["trials"]}

    def test_original_experiment_identity_and_split_are_inherited(self):
        self.assertEqual(set(self.records), set(self.original))
        self.assertEqual(len(self.records), 754)
        counts = Counter()
        for run_id, record in self.records.items():
            original = self.original[run_id]
            self.assertEqual(record["split"], original["split"])
            self.assertEqual(record["motor_id"] == "B", record["split"] == "transfer_test")
            for field in ("motor", "pwm", "load_kg", "repetition"):
                self.assertEqual(record[field], original[field])
            physical = np.asarray([record["current_A"], record["voltage_V"]], dtype=np.float64).T.copy()
            self.assertEqual(hashlib.sha256(physical.tobytes()).hexdigest(), original["signal_sha256"])
            counts[record["split"]] += 1
        self.assertEqual(counts, {"train": 206, "validation": 68, "test": 79, "transfer_test": 401})

    def test_new_class_indices_do_not_inherit_legacy_binary_convention(self):
        self.assertEqual(self.manifest["class_to_index"], {"loaded": 0, "no_load": 1})
        for record in self.records.values():
            expected = 0 if record["load_kg"] > 0 else 1
            self.assertEqual(record["class_index"], expected)
            self.assertEqual(record["label"], expected)
            self.assertEqual(record["class_name"], self.manifest["class_names"][expected])

    def test_causal_windows_are_complete_and_never_cross_runs(self):
        by_run = defaultdict(list)
        self.assertEqual(len({window["window_id"] for window in self.windows}), 1508)
        for window in self.windows:
            record = self.records[window["run_id"]]
            self.assertEqual(window["split"], record["split"])
            self.assertEqual(window["class_index"], record["class_index"])
            self.assertEqual(window["end_index"] - window["start_index"] + 1, 128)
            self.assertGreaterEqual(window["start_index"], 0)
            self.assertLess(window["end_index"], len(record["current_A"]))
            by_run[window["run_id"]].append((window["start_index"], window["end_index"]))
        self.assertEqual(set(by_run), set(self.records))
        for intervals in by_run.values():
            self.assertEqual(intervals, [(0, 127), (10, 137)])

    def test_fixed_lists_cover_exact_splits_and_transfer_is_separate(self):
        annotations = DATA / "ti_dataset" / "annotations"
        self.assertEqual({item.name for item in annotations.glob("*.txt")}, {
            "instances_train_list.txt", "instances_val_list.txt", "instances_test_list.txt"})
        seen = set()
        for split, list_name in (("train", "train"), ("validation", "val"), ("test", "test"), ("transfer_test", "transfer_test")):
            dataset = DATA / ("transfer_dataset" if split == "transfer_test" else "ti_dataset")
            lines = (dataset / "annotations" / f"instances_{list_name}_list.txt").read_text(encoding="utf-8").splitlines()
            actual = {Path(line).stem for line in lines}
            expected = {run_id for run_id, record in self.records.items() if record["split"] == split}
            self.assertEqual(actual, expected)
            self.assertEqual(len(lines), len(actual))
            self.assertFalse(seen.intersection(actual))
            seen.update(actual)
            for line in lines:
                self.assertEqual(len(Path(line).parts), 2)
                self.assertTrue((dataset / "classes" / line).is_file())
                self.assertEqual(Path(line).parent.name, self.records[Path(line).stem]["class_name"])

    def test_csv_and_records_preserve_raw_current_time_and_physical_units(self):
        for record in self.records.values():
            path = DATA / record["metadata"]["csv_path"]
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ["time", "current_A"])
                rows = list(reader)
            self.assertEqual(len(rows), 140)
            np.testing.assert_array_equal([float(row["current_A"]) for row in rows], record["current_A"])
            np.testing.assert_array_equal([float(row["time"]) for row in rows], record["time"])
            self.assertEqual(record["time_s"][0], 0)
            np.testing.assert_allclose(record["time_s"], np.asarray(record["time"]) - record["time"][0], rtol=0, atol=1e-15)
            intervals = np.diff(record["time_s"])
            self.assertTrue(np.all((intervals >= .008) & (intervals <= .012)))
            self.assertTrue(np.isfinite(record["current_A"]).all())
            self.assertTrue(np.isfinite(record["voltage_V"]).all())

    def test_content_hashes_detect_stale_outputs(self):
        for table in ("artifact_sha256", "csv_sha256", "annotation_sha256"):
            for relative, expected in self.manifest[table].items():
                self.assertEqual(hashlib.sha256((DATA / relative).read_bytes()).hexdigest(), expected, relative)
        source = Path(self.manifest["source"]["path"])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), self.manifest["source"]["sha256"])
        original_split = Path(self.manifest["fixed_split"]["source_path"])
        self.assertEqual((DATA / "split_manifest.json").read_bytes(), original_split.read_bytes())

    def test_output_escape_is_rejected(self):
        from scripts.prepare_data import checked_output
        with self.assertRaisesRegex(ValueError, "authorized project"):
            checked_output(ROOT.parent / "outside")


if __name__ == "__main__":
    unittest.main()
