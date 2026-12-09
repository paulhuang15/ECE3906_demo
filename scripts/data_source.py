"""Original workbook reader, selectively adapted from the prior motor demo.

Reads external source files only; does not import or execute prior training code.
Original trial boundaries, common active interval, physical signs and units are
preserved. Label mapping and fixed split inheritance belong to prepare_data.py.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import posixpath
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import numpy as np

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
SAMPLE_RATE = 100
ACTIVE_SAMPLES = 140
SOURCE_URL = "https://data.mendeley.com/datasets/2rkpsss6fd/2"
SOURCE_AUTHORS = ["Wallace dos Reis", "Giselle Couto", "Orides Morandin Junior"]
FILTER_LIMITATION = "The authors describe the published physical current, voltage and speed columns as filtered. This project's windowing and inference are causal, but acquisition/filter causality has not been verified; end-to-end real-time sensor validity cannot be inferred."


@dataclass
class Trial:
    id: str
    motor: str
    pwm: int
    load_kg: int
    repetition: int
    sheet: str
    source_range: str
    raw_samples: int
    full_signal_sha256: str
    active_start_index: int
    data: np.ndarray  # original time_us, current_A, motor_voltage_V, status, PWM
    split: str = ""


def _column_index(reference: str) -> int:
    value = 0
    for character in reference:
        if character.isalpha():
            value = value * 26 + ord(character) - 64
    return value


def _column_name(index: int) -> str:
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _sheet_rows(archive: ZipFile, name: str, strings: list[str]):
    """Stream XLSX cells with stdlib; no Excel installation/openpyxl required."""
    with archive.open(name) as stream:
        for _, element in ET.iterparse(stream, events=("end",)):
            if element.tag != NS + "row":
                continue
            cells = {}
            for cell in element:
                value = cell.find(NS + "v")
                if value is None:
                    continue
                key = _column_index(cell.attrib["r"])
                cells[key] = strings[int(value.text)] if cell.attrib.get("t") == "s" else float(value.text)
            yield int(element.attrib["r"]), cells
            element.clear()


def read_trials(source: Path) -> tuple[list[Trial], dict]:
    """Recover each header-delimited run from each independent column block.

    A repeated header begins a new physical run. Time must strictly increase
    within that run: an unlabelled reset raises instead of silently creating
    synthetic independent trials. Only common PWM conditions 40–100 are used.
    """
    trials = []
    counts = Counter()
    dt_values = []
    with ZipFile(source) as archive:
        strings = ["".join(item.itertext()) for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.attrib["Id"]: posixpath.normpath(posixpath.join("xl", rel.attrib["Target"]))
                   for rel in relationships}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        for sheet in workbook.find(NS + "sheets"):
            name = sheet.attrib["name"]
            if name not in {f"Step{kind}-Motor{motor}" for kind in ("NoLoad", "Loaded") for motor in "AB"}:
                continue
            motor = name[-1]
            active_blocks = {}
            repetitions = Counter()

            def finish(column):
                block = active_blocks.get(column)
                if not block or not block["rows"]:
                    return
                pwm, load = block["pwm"], block["load"]
                repetitions[(pwm, load)] += 1
                if pwm not in range(40, 101, 10):
                    return
                raw = np.asarray(block["rows"], dtype=np.float64)
                if not np.isfinite(raw).all() or np.any(np.diff(raw[:, 0]) <= 0):
                    raise ValueError(f"Invalid values/unlabelled time reset: {name} column {column}")
                active = np.flatnonzero(raw[:, 4] > 0)
                if len(active) < ACTIVE_SAMPLES:
                    raise ValueError(f"Run too short for fixed interval: {name} column {column}")
                start = int(active[0])
                selected = raw[start:start + ACTIVE_SAMPLES].copy()
                expected_pwm = int(255 * pwm / 100)
                if len(selected) != ACTIVE_SAMPLES or not np.all(selected[:, 4] == expected_pwm):
                    raise ValueError(f"PWM is not constant in common interval: {name} column {column}")
                if not np.all(selected[:, 3] == 1):
                    raise ValueError(f"Inactive motor in common interval: {name} column {column}")
                diffs = np.diff(selected[:, 0]) / 1e6
                if np.any((diffs < 0.008) | (diffs > 0.012)):
                    raise ValueError(f"Unexpected sampling gap: {name} column {column}")
                dt_values.extend(diffs.tolist())
                repetition = repetitions[(pwm, load)]
                source_range = f"{_column_name(column)}{block['header_row']}:{_column_name(column+11)}{block['last_row']}"
                trials.append(Trial(
                    id=f"{motor}-pwm{pwm:03d}-load{load}-r{repetition:02d}", motor=motor,
                    pwm=pwm, load_kg=load, repetition=repetition, sheet=name,
                    source_range=source_range, raw_samples=len(raw), active_start_index=start, data=selected,
                    full_signal_sha256=hashlib.sha256(raw[:, 1:3].tobytes()).hexdigest(),
                ))

            for row_number, row in _sheet_rows(archive, targets[sheet.attrib[REL + "id"]], strings):
                for column, value in row.items():
                    if isinstance(value, str) and value.startswith("Trial Description - Step"):
                        finish(column)
                        counts["header_delimited_runs"] += 1
                        if int(row[column + 1]) not in range(40, 101, 10):
                            counts["excluded_unmatched_pwm"] += 1
                        active_blocks[column] = {"pwm": int(row[column + 1]),
                                                 "load": int(row[column + 3]) if "Loaded" in name else 0,
                                                 "header_row": row_number, "rows": [], "last_row": row_number}
                for column, block in active_blocks.items():
                    if block["pwm"] not in range(40, 101, 10):
                        continue
                    first = row.get(column)
                    if not isinstance(first, float):
                        continue
                    fields = [row.get(column + offset) for offset in (0, 4, 9, 10, 11)]
                    if not all(isinstance(value, float) for value in fields):
                        raise ValueError(f"Missing signal cell: {name}, row {row_number}, column {column}")
                    block["rows"].append(fields)
                    block["last_row"] = row_number
            for column in active_blocks:
                finish(column)
    if not trials:
        raise ValueError("No compatible step experiment sheets found")
    # Duplicate signal records cannot provide independent evidence. Fail loudly.
    fingerprints = {}
    full_fingerprints = {}
    for trial in trials:
        digest = hashlib.sha256(trial.data[:, 1:3].tobytes()).hexdigest()
        if digest in fingerprints:
            raise ValueError(f"Duplicate signal intervals: {trial.id} and {fingerprints[digest]}")
        fingerprints[digest] = trial.id
        if trial.full_signal_sha256 in full_fingerprints:
            raise ValueError(f"Duplicate complete signal records: {trial.id} and {full_fingerprints[trial.full_signal_sha256]}")
        full_fingerprints[trial.full_signal_sha256] = trial.id
    counts["retained_trials"] = len(trials)
    return sorted(trials, key=lambda t: t.id), {
        **dict(counts), "duplicate_intervals": 0, "duplicate_full_records": 0,
        "sample_interval_seconds": {"min": min(dt_values), "median": float(np.median(dt_values)), "max": max(dt_values)},
        "all_active_start_indices": sorted({trial.active_start_index for trial in trials}),
        "validation_checks": ["Strictly increasing time within every header-delimited run",
                              "Finite current and voltage", "No duplicate retained signal intervals or complete current/voltage records",
                              "Constant expected PWM and active MotorStatus throughout retained interval",
                              "Sampling intervals within 8–12 ms"],
    }

