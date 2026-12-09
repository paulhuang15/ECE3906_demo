"""Validate telemetry format and optional model binding; never proves board execution.

Uses only the standard library and the explicitly supported JSON Schema keywords
used by the local telemetry.schema.json. No transport, firmware driver or control
command is implemented by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((Path(__file__).with_name("telemetry.schema.json")).read_text(encoding="utf-8"))
INTEGER_RANGES = {"int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767),
                  "uint16": (0, 65535), "int32": (-2147483648, 2147483647)}


class TelemetryError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise TelemetryError(message)


def decode_contract_id(manifest):
    canonical = json.dumps(manifest["output_decode"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check(value, schema, path="packet"):
    if "$ref" in schema:
        _require(schema["$ref"].startswith("#/$defs/"), "Unsupported schema reference")
        return _check(value, SCHEMA["$defs"][schema["$ref"].split("/")[-1]], path)
    if "anyOf" in schema:
        for candidate in schema["anyOf"]:
            try:
                _check(value, candidate, path)
                return
            except TelemetryError:
                pass
        raise TelemetryError(f"{path}: does not match allowed value types")
    if "const" in schema:
        _require(type(value) is type(schema["const"]) and value == schema["const"], f"{path}: unexpected constant")
    if "enum" in schema:
        _require(value in schema["enum"], f"{path}: unsupported value {value!r}")
    kind = schema.get("type")
    allowed = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
               "integer": type(value) is int, "number": type(value) in (int, float),
               "boolean": type(value) is bool, "null": value is None}
    if kind:
        _require(allowed[kind], f"{path}: expected {kind}")
    if type(value) in (int, float):
        _require(not isinstance(value, float) or math.isfinite(value), f"{path}: nonfinite number")
        if "minimum" in schema:
            _require(value >= schema["minimum"], f"{path}: below minimum")
        if "maximum" in schema:
            _require(value <= schema["maximum"], f"{path}: above maximum")
        if "exclusiveMinimum" in schema:
            _require(value > schema["exclusiveMinimum"], f"{path}: must be positive")
    if isinstance(value, str):
        _require(len(value) >= schema.get("minLength", 0), f"{path}: empty string")
        _require(len(value) <= schema.get("maxLength", sys.maxsize), f"{path}: string too long")
        if "pattern" in schema:
            _require(re.fullmatch(schema["pattern"], value) is not None, f"{path}: invalid string format")
    if isinstance(value, dict):
        fields = schema.get("properties", {})
        _require(set(schema.get("required", [])).issubset(value), f"{path}: missing required fields")
        if schema.get("additionalProperties") is False:
            _require(set(value).issubset(fields), f"{path}: unexpected fields {set(value) - set(fields)}")
        for key in value:
            if key in fields:
                _check(value[key], fields[key], f"{path}.{key}")
    if isinstance(value, list):
        _require(len(value) >= schema.get("minItems", 0), f"{path}: too few values")
        if schema.get("uniqueItems"):
            _require(len({json.dumps(item, sort_keys=True) for item in value}) == len(value), f"{path}: duplicate values")
        for index, item in enumerate(value):
            _check(item, schema.get("items", {}), f"{path}[{index}]")


def validate_packet(packet, manifest=None):
    _check(packet, SCHEMA)
    synthetic = packet["source"] == "synthetic_format_example"
    _require(packet["execution_location"] == ("synthetic" if synthetic else "F28P55 NPU"), "Source and execution location disagree")
    window, quality = packet["window"], packet["quality"]
    _require(window["end_sample"] >= window["start_sample"], "Window ends before its start")
    if quality["valid"]:
        _require(not any(quality[key] for key in ("dropped_samples", "saturated", "timestamp_error", "driver_fault")), "Faulted input cannot be marked valid")
        _require(not packet["faults"], "Faulted inference cannot be marked valid")
        _require(quality["sample_count"] == window["end_sample"] - window["start_sample"] + 1, "Valid window sample count differs from inclusive indices")
        _require(packet["raw_output"] is not None and packet["predicted_class"] is not None, "Valid inference requires output and class")
    else:
        _require(packet["raw_output"] is None and packet["predicted_class"] is None, "Invalid input must not produce a normal/default classification")
    output = packet["raw_output"]
    if output is not None:
        if output["dtype"] in INTEGER_RANGES:
            low, high = INTEGER_RANGES[output["dtype"]]
            _require(all(type(value) is int and low <= value <= high for value in output["values"]), "Raw integer output is fractional or outside declared dtype")
        else:
            _require(all(abs(value) <= 3.4028234663852886e38 for value in output["values"]), "Raw float32 output exceeds its range")
        _require(packet["predicted_class"]["index"] < len(output["values"]), "Class index exceeds output width")
    if packet["task_id"] == "public_motor_load":
        _require(window["input_signals"] == ["current_A"], "Public motor model requires only current_A")
        _require(window["sample_rate_hz"] == 100, "Public motor model requires nominal 100 Hz")
        if quality["valid"]:
            _require(quality["sample_count"] == 128, "Public motor model requires 128 complete samples")
            _require(len(output["values"]) == 2, "Public motor model requires two outputs")
            _require(packet["predicted_class"]["name"] == ["loaded", "no_load"][packet["predicted_class"]["index"]], "Public class name/index mismatch")
        _require(packet.get("event_timestamps_us", {}).get("t_contact") is None, "Public load data cannot provide pinch-contact ground truth")
    events = packet.get("event_timestamps_us", {})
    for name, timestamp in events.items():
        if timestamp is not None:
            _require(timestamp <= packet["device_time_us"], f"{name} occurs after telemetry timestamp")
    if events.get("t_contact") is not None:
        _require(bool(packet.get("event_truth_source")), "Contact timestamp requires independent truth-source description")
    if manifest is not None:
        for field in ("model_id", "task_id", "preprocessing_version"):
            _require(packet[field] == manifest[field], f"Manifest mismatch: {field}")
        quant_path = manifest["backends"]["ti_quant_pc"]["path"]
        _require(packet["model_sha256"] == manifest["artifact_hashes"][quant_path], "Manifest mismatch: quantized model hash")
        _require(window["sample_rate_hz"] == manifest["sample_rate_hz"], "Manifest mismatch: sample rate")
        _require(window["input_signals"] == manifest["input_signals"], "Manifest mismatch: input signals")
        if quality["valid"]:
            _require(quality["sample_count"] == manifest["window_samples"], "Manifest mismatch: window length")
            classes = manifest["class_names"]
            _require(len(output["values"]) == len(classes), "Manifest mismatch: output width")
            _require(packet["predicted_class"]["name"] == classes[packet["predicted_class"]["index"]], "Manifest mismatch: class mapping")
            _require(output["decode_id"] == decode_contract_id(manifest), "Manifest mismatch: raw-output decoding contract")
    return {"valid_format": True, "format_only": True, "board_execution_verified": False, "synthetic": synthetic}


def validate_stream(packets, manifest=None):
    states = {}
    synthetic_count = 0
    count = 0
    for packet in packets:
        result = validate_packet(packet, manifest)
        key = (packet["source"], packet["board_id"], packet["session_id"], packet["clock_id"])
        previous = states.get(key)
        if previous is not None:
            _require(packet["sequence"] > previous[0], "Sequence is repeated or out of order within a session")
            _require(packet["device_time_us"] > previous[1], "Device time is repeated or runs backwards; restart session/clock after reset")
        states[key] = (packet["sequence"], packet["device_time_us"])
        synthetic_count += int(result["synthetic"])
        count += 1
    _require(count > 0, "Telemetry stream is empty")
    return {"status": "passed", "records": count, "synthetic_records": synthetic_count, "format_only": True,
            "board_execution_verified": False, "model_bound": manifest is not None,
            "note": "Valid packet declarations do not authenticate a board or establish NPU execution, timing or control performance."}


def read_jsonl(path):
    def reject_constant(value):
        raise TelemetryError(f"JSON contains nonfinite token {value}")
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line, parse_constant=reject_constant)
            except (ValueError, TelemetryError) as error:
                raise TelemetryError(f"Line {line_number}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--manifest", type=Path, help="Bind declaration to a saved model manifest; still not hardware proof")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
    try:
        print(json.dumps(validate_stream(read_jsonl(args.jsonl), manifest), indent=2))
    except (TelemetryError, OSError, KeyError) as error:
        print(json.dumps({"status": "failed", "format_only": True, "error": str(error)}, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
