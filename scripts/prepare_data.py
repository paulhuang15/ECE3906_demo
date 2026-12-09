"""Derive TI raw-current CSVs without changing the original workbook or split.

Run with Python -B; all generated outputs are restricted to this project root.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .data_source import ACTIVE_SAMPLES, FILTER_LIMITATION, SAMPLE_RATE, SOURCE_AUTHORS, SOURCE_URL, read_trials
else:
    from data_source import ACTIVE_SAMPLES, FILTER_LIMITATION, SAMPLE_RATE, SOURCE_AUTHORS, SOURCE_URL, read_trials

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "ece3906test" / "MotorsData_rev.xlsx"
SPLIT_SOURCE = ROOT.parent / "ece3906test" / "artifacts" / "split_manifest.json"
EXPECTED_SOURCE_HASH = "85203c4b3ad6fbdd05221e1be7fd41ce733376c0f316d7fd5542b604a6854605"
WINDOW_SAMPLES = 128
STRIDE_SAMPLES = 10
CLASS_NAMES = ["loaded", "no_load"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
SPLITS = ("train", "validation", "test", "transfer_test")
EXPECTED_RUN_COUNTS = {"train": 206, "validation": 68, "test": 79, "transfer_test": 401}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value, *, compact=False):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=None if compact else 2,
                               allow_nan=False) + "\n", encoding="utf-8")


def checked_output(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Output must remain inside authorized project directory: {ROOT}")
    return resolved


def inherit_splits(trials, manifest):
    """Match every original run and signal hash before inheriting its split."""
    original = {item["id"]: item for item in manifest["trials"]}
    if len(original) != len(manifest["trials"]):
        raise ValueError("Duplicate run IDs in original split manifest")
    if set(original) != {trial.id for trial in trials}:
        raise ValueError("Recovered workbook runs differ from fixed split manifest")
    for trial in trials:
        reference = original[trial.id]
        for key, actual in {
            "motor": trial.motor, "pwm": trial.pwm, "load_kg": trial.load_kg,
            "repetition": trial.repetition, "sheet": trial.sheet,
            "source_range": trial.source_range, "raw_samples": trial.raw_samples,
            "active_start_index": trial.active_start_index, "retained_samples": len(trial.data),
            "full_signal_sha256": trial.full_signal_sha256,
            "signal_sha256": hashlib.sha256(trial.data[:, 1:3].tobytes()).hexdigest(),
        }.items():
            if reference[key] != actual:
                raise ValueError(f"Source identity mismatch for {trial.id}: {key}")
        trial.split = reference["split"]
        if trial.split not in SPLITS:
            raise ValueError(f"Unrecognized split {trial.split}")
        if (trial.motor == "B") != (trial.split == "transfer_test"):
            raise ValueError("Motor B must be isolated in transfer_test")
    if dict(Counter(trial.split for trial in trials)) != EXPECTED_RUN_COUNTS:
        raise ValueError("Fixed experiment counts differ from expected source")


def prepare(source: Path = SOURCE, split_source: Path = SPLIT_SOURCE, output: Path = ROOT / "data"):
    output = checked_output(output)
    source_hash, split_hash = sha256(source), sha256(split_source)
    if source_hash != EXPECTED_SOURCE_HASH:
        raise ValueError("Workbook hash differs from the version approved for this dataset")
    original = json.loads(split_source.read_text(encoding="utf-8"))
    original_by_id = {item["id"]: item for item in original["trials"]}
    if original["source_sha256"] != source_hash:
        raise ValueError("Original split manifest does not describe the current workbook")
    print("Reading original workbook (read-only)...", flush=True)
    trials, audit = read_trials(source)
    inherit_splits(trials, original)
    output.mkdir(parents=True, exist_ok=True)
    training_dataset = output / "ti_dataset"
    transfer_dataset = output / "transfer_dataset"
    for dataset in (training_dataset, transfer_dataset):
        for class_name in CLASS_NAMES:
            (dataset / "classes" / class_name).mkdir(parents=True, exist_ok=True)
        (dataset / "annotations").mkdir(parents=True, exist_ok=True)
    expected_annotations = {"instances_train_list.txt", "instances_val_list.txt", "instances_test_list.txt"}
    unexpected = {path.name for path in (training_dataset / "annotations").glob("*.txt")} - expected_annotations
    if unexpected:
        raise ValueError(f"Ambiguous annotation files; move these out of annotations: {sorted(unexpected)}")
    lists = {split: [] for split in SPLITS}
    records, windows, csv_hashes = [], [], {}
    for trial in trials:
        class_name = "loaded" if trial.load_kg > 0 else "no_load"
        class_index = CLASS_TO_INDEX[class_name]
        dataset = transfer_dataset if trial.split == "transfer_test" else training_dataset
        relative = f"{class_name}/{trial.id}.csv"
        csv_path = dataset / "classes" / relative
        time_seconds = trial.data[:, 0] / 1e6
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["time", "current_A"])
            writer.writerows(zip(time_seconds.tolist(), trial.data[:, 1].tolist()))
        lists[trial.split].append(relative)
        csv_hashes[csv_path.relative_to(output).as_posix()] = sha256(csv_path)
        records.append({
            "id": trial.id, "run_id": trial.id, "session_id": f"public-{trial.motor}-{trial.sheet}",
            "motor": trial.motor, "motor_id": trial.motor, "pwm": trial.pwm,
            "load_kg": trial.load_kg, "repetition": trial.repetition, "split": trial.split,
            "class_name": class_name, "class_index": class_index, "label": class_index,
            "sample_rate_hz": SAMPLE_RATE, "time": time_seconds.tolist(),
            "time_s": (time_seconds - time_seconds[0]).tolist(),
            "current_A": trial.data[:, 1].tolist(), "voltage_V": trial.data[:, 2].tolist(),
            "source": {key: original_item for key, original_item in original_by_id[trial.id].items()
                       if key in {"sheet", "source_range", "active_start_index", "raw_samples", "signal_sha256", "full_signal_sha256"}},
            "quality": {"valid_samples": ACTIVE_SAMPLES, "finite": True, "time_monotonic": True,
                        "sampling_interval_range_s": [float(np.diff(time_seconds).min()), float(np.diff(time_seconds).max())],
                        "saturation": "not_reported", "drive_fault": "not_reported"},
            "metadata": {"task_id": "public_motor_load", "label_source": "published hanging mass condition",
                         "current_unit": "A", "voltage_unit": "V", "time_unit": "s",
                         "voltage_measurement": "motor voltage, not assumed to be supply voltage",
                         "calibration_version": "source_not_reported", "hardware_version": "source_not_reported",
                         "firmware_version": "source_not_reported", "csv_path": csv_path.relative_to(output).as_posix()},
        })
        for start in range(0, ACTIVE_SAMPLES - WINDOW_SAMPLES + 1, STRIDE_SAMPLES):
            end = start + WINDOW_SAMPLES - 1
            windows.append({"window_id": f"{trial.id}-s{start:03d}-e{end:03d}", "run_id": trial.id,
                            "split": trial.split, "start_index": start, "end_index": end,
                            "class_name": class_name, "class_index": class_index})
    annotation_hashes = {}
    for split, filenames in lists.items():
        dataset = transfer_dataset if split == "transfer_test" else training_dataset
        file_split = {"validation": "val", "transfer_test": "transfer_test"}.get(split, split)
        path = dataset / "annotations" / f"instances_{file_split}_list.txt"
        path.write_text("\n".join(filenames) + "\n", encoding="utf-8")
        annotation_hashes[path.relative_to(output).as_posix()] = sha256(path)
    contract = {"schema_version": 1, "task_id": "public_motor_load", "sample_rate_hz": SAMPLE_RATE,
                "window_samples": WINDOW_SAMPLES, "stride_samples": STRIDE_SAMPLES,
                "class_names": CLASS_NAMES, "class_to_index": CLASS_TO_INDEX}
    write_json(output / "records.json", {**contract, "records": records}, compact=True)
    write_json(output / "window_manifest.json", {**contract, "index_convention": "zero_based_end_inclusive",
                                                "windows": windows})
    # Preserve the inherited evidence verbatim as a local, versioned read-only reference.
    (output / "split_manifest.json").write_bytes(split_source.read_bytes())
    split_counts = {}
    for split in SPLITS:
        selected = [record for record in records if record["split"] == split]
        split_counts[split] = {"runs": len(selected), "trials": len(selected),
                               "windows": sum(window["split"] == split for window in windows),
                               "class_runs": dict(Counter(record["class_name"] for record in selected)),
                               "class_windows": dict(Counter(window["class_name"] for window in windows if window["split"] == split))}
    derived_hashes = {name: sha256(output / name) for name in ("records.json", "window_manifest.json", "split_manifest.json")}
    content_hash = hashlib.sha256(json.dumps({**csv_hashes, **annotation_hashes}, sort_keys=True).encode()).hexdigest()
    manifest = {
        **contract, "dataset_id": "public-motor-load-raw-current-128-stride10-v1",
        "source": {"path": str(source.resolve()), "sha256": source_hash,
                   "title": "Permanent Magnet Direct Current Worm Geared Motor Data: Voltage, Current, and Speed",
                   "authors": SOURCE_AUTHORS, "url": SOURCE_URL, "doi": "10.17632/2rkpsss6fd.2", "version": 2,
                   "license": "CC BY 4.0 (as recorded by the original project)"},
        "fixed_split": {"source_path": str(split_source.resolve()), "sha256": split_hash,
                        "rule": original["split_rule"], "inherited_by_run_id_and_signal_hash": True,
                        "transfer_data_usage": "evaluation_only; excluded from training, calibration, QAT and selection"},
        "dataset_hash": content_hash, "split_hash": split_hash, "source_sha256": source_hash,
        "retained_samples_per_run": ACTIVE_SAMPLES, "split_counts": split_counts,
        "input_signals": ["current_A"], "display_only_signals": ["voltage_V"],
        "signal_units": {"current_A": "A", "voltage_V": "V", "time": "s"},
        "preprocessing": {"version": "raw-current-causal-v1", "normalization": "none", "fitted_parameters": {},
                          "window_alignment": "trailing; indices inclusive", "short_tail": "drop", "padding": "none",
                          "input_layout": "NCHW", "expected_input_shape": [1, 1, WINDOW_SAMPLES, 1],
                          "dtype": "float32", "time_conversion": "source microseconds / 1e6; no synthetic resampling"},
        "csv_header": ["time", "current_A"],
        "class_mapping_evidence": "TI tinyml_tinyverse/common/datasets/timeseries_dataset.py: _get_classes sorts parent directory names; _process_targets enumerates classes.",
        "class_mapping_note": "New TI label indices differ from the legacy binary label: loaded=0, no_load=1.",
        "source_audit": audit, "limitations": [FILTER_LIMITATION, "Public load classification is not pinch-event ground truth.",
                                                "100 Hz is nominal; original timestamps are preserved.",
                                                "128 samples are 1.28 s nominal history, not measured protection response time."],
        "artifact_sha256": derived_hashes, "annotation_sha256": annotation_hashes, "csv_sha256": csv_hashes,
    }
    write_json(output / "dataset_manifest.json", manifest)
    print(json.dumps({"dataset_hash": content_hash, "split_counts": split_counts, "output": str(output)}, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--split-source", type=Path, default=SPLIT_SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.source, args.split_source, args.output)


if __name__ == "__main__":
    main()
