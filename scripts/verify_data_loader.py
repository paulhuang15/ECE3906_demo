"""Compare the installed TI loader with every exported Motor A input window."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
for variable, directory in {
    "TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp", "MPLCONFIGDIR": "matplotlib",
    "TORCH_HOME": "torch", "XDG_CACHE_HOME": "cache", "NUMBA_CACHE_DIR": "numba",
}.items():
    target = ROOT / ".cache" / "data_loader" / directory
    target.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(target)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from tinyml_tinyverse.common.datasets.timeseries_dataset import GenericTSDataset
import tinyml_tinyverse.common.datasets.timeseries_dataset as dataset_module


def verify():
    records_document = json.loads((ROOT / "data" / "records.json").read_text(encoding="utf-8"))
    windows_document = json.loads((ROOT / "data" / "window_manifest.json").read_text(encoding="utf-8"))
    records = {item["run_id"]: item for item in records_document["records"]}
    windows_by_run = {}
    for window in windows_document["windows"]:
        windows_by_run.setdefault(window["run_id"], []).append(window)
    results = {}
    for split in ("train", "validation", "test"):
        dataset = GenericTSDataset(
            subset=split, dataset_dir=str(ROOT / "data" / "ti_dataset" / "classes"),
            transforms=["SimpleWindow"], feat_ext_transform=[], variables=1,
            frame_size=128, stride_size=10 / 128, keep_short_tails=False, scale=None,
            sampling_rate=100, new_sr=100,
        ).prepare()
        if dataset.label_map != records_document["class_to_index"]:
            raise AssertionError(f"Actual TI class map differs: {dataset.label_map}")
        expected_count = sum(len(windows_by_run[item["run_id"]]) for item in records.values() if item["split"] == split)
        if dataset.X.shape != (expected_count, 1, 128, 1):
            raise AssertionError(f"Unexpected actual TI input shape: {dataset.X.shape}")
        occurrence = {}
        maximum_error = 0.0
        checked = []
        for index, filename in enumerate(dataset.file_names):
            run_id = Path(filename).stem
            record = records[run_id]
            if record["split"] != split or record["motor_id"] != "A":
                raise AssertionError("TI dataset includes an experiment from the wrong split")
            offset = occurrence.get(run_id, 0)
            occurrence[run_id] = offset + 1
            window = windows_by_run[run_id][offset]
            current = np.asarray(record["current_A"][window["start_index"]:window["end_index"] + 1], dtype=np.float32)
            actual = dataset.X[index].astype(np.float32).reshape(-1)
            np.testing.assert_array_equal(actual, current)
            if dataset.Y[index] != record["class_index"]:
                raise AssertionError(f"Actual TI label differs for {run_id}")
            maximum_error = max(maximum_error, float(np.max(np.abs(actual - current))))
            checked.append(window["window_id"])
        results[split] = {"windows": len(checked), "shape": list(dataset.X.shape),
                          "class_to_index": dataset.label_map, "max_absolute_float32_error": maximum_error,
                          "window_ids_sha256": hashlib.sha256("\n".join(checked).encode()).hexdigest()}
    module_path = Path(dataset_module.__file__)
    result = {"schema_version": 1, "status": "passed", "runtime": "installed TI GenericTSDataset.prepare",
              "loader_path": str(module_path), "loader_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
              "comparison": "Exact float32 equality for every sample, label and retained window; no normalization, padding or cross-run windows.",
              "preparation": {"transforms": ["SimpleWindow"], "variables": 1, "frame_size": 128,
                              "stride_size": 10 / 128, "keep_short_tails": False, "scale": None},
              "splits": results,
              "records_sha256": hashlib.sha256((ROOT / "data" / "records.json").read_bytes()).hexdigest(),
              "window_manifest_sha256": hashlib.sha256((ROOT / "data" / "window_manifest.json").read_bytes()).hexdigest()}
    (ROOT / "data" / "loader_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify()
