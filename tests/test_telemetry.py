"""Synthetic protocol examples test syntax/contracts only; no board is exercised."""
import copy
from pathlib import Path
import unittest

from firmware.validate_telemetry import TelemetryError, decode_contract_id, read_jsonl, validate_packet, validate_stream

ROOT = Path(__file__).resolve().parents[1]


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.packet = next(read_jsonl(ROOT / "firmware" / "examples" / "telemetry.synthetic.jsonl"))

    def test_synthetic_example_is_only_format_evidence(self):
        result = validate_stream([self.packet])
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["format_only"])
        self.assertFalse(result["board_execution_verified"])
        self.assertEqual(result["synthetic_records"], 1)

    def test_board_declaration_does_not_prove_board_execution(self):
        self.packet.update(source="board", execution_location="F28P55 NPU")
        result = validate_packet(self.packet)
        self.assertFalse(result["board_execution_verified"])
        self.assertTrue(result["format_only"])

    def test_source_and_location_cannot_conflict(self):
        self.packet["execution_location"] = "F28P55 NPU"
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)

    def test_nonfinite_out_of_range_fractional_raw_values_rejected(self):
        for value in (float("nan"), float("inf"), 40000, 0.5, True):
            with self.subTest(value=value):
                packet = copy.deepcopy(self.packet)
                packet["raw_output"]["values"][0] = value
                with self.assertRaises(TelemetryError):
                    validate_packet(packet)

    def test_invalid_input_has_no_default_normal_class(self):
        self.packet["quality"]["valid"] = False
        self.packet["quality"]["dropped_samples"] = 1
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)
        self.packet["raw_output"] = None
        self.packet["predicted_class"] = None
        validate_packet(self.packet)

    def test_valid_input_rejects_quality_faults_and_short_windows(self):
        for field, value in (("dropped_samples", 1), ("saturated", True), ("timestamp_error", True), ("driver_fault", True), ("sample_count", 127)):
            with self.subTest(field=field):
                packet = copy.deepcopy(self.packet)
                packet["quality"][field] = value
                with self.assertRaises(TelemetryError):
                    validate_packet(packet)

    def test_class_index_and_name_respect_new_task_mapping(self):
        self.packet["predicted_class"]["name"] = "no_load"
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)
        self.packet["predicted_class"]["index"] = 99
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)

    def test_repeated_sequence_and_clock_reset_need_new_session(self):
        with self.assertRaises(TelemetryError):
            validate_stream([self.packet, self.packet])
        next_packet = copy.deepcopy(self.packet)
        next_packet["sequence"] += 1
        with self.assertRaises(TelemetryError):
            validate_stream([self.packet, next_packet])
        next_packet["session_id"] += "-new-session"
        next_packet["sequence"] = 0
        next_packet["device_time_us"] = 0
        validate_stream([self.packet, next_packet])

    def test_public_load_task_rejects_pinch_truth(self):
        self.packet["event_timestamps_us"] = {"t_contact": 100}
        self.packet["event_truth_source"] = "synthetic format source"
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)

    def test_pinch_contact_requires_separate_truth_source(self):
        self.packet["task_id"] = "window_pinch_v1"
        self.packet["event_timestamps_us"] = {"t_contact": 100}
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)
        self.packet["event_truth_source"] = "synthetic independent contact fixture"
        validate_packet(self.packet)
        self.packet["event_timestamps_us"]["t_contact"] = self.packet["device_time_us"] + 1
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet)

    def test_model_binding_rejects_wrong_hash_version_or_decoder(self):
        manifest = {"model_id": self.packet["model_id"], "task_id": self.packet["task_id"],
                    "preprocessing_version": self.packet["preprocessing_version"],
                    "sample_rate_hz": 100, "input_signals": ["current_A"], "window_samples": 128,
                    "class_names": ["loaded", "no_load"], "backends": {"ti_quant_pc": {"path": "quant.onnx"}},
                    "artifact_hashes": {"quant.onnx": self.packet["model_sha256"]},
                    "output_decode": {"kind": "affine_quantized_logits", "scale": 0.01, "zero_point": 0}}
        self.packet["raw_output"]["decode_id"] = decode_contract_id(manifest)
        validate_packet(self.packet, manifest)
        for field, value in (("model_id", "other-model"), ("model_sha256", "a" * 64), ("preprocessing_version", "different")):
            with self.subTest(field=field):
                packet = copy.deepcopy(self.packet)
                packet[field] = value
                with self.assertRaises(TelemetryError):
                    validate_packet(packet, manifest)
        self.packet["raw_output"]["decode_id"] = "stale-decoder"
        with self.assertRaises(TelemetryError):
            validate_packet(self.packet, manifest)

    def test_unknown_fields_bad_units_bool_sequence_and_empty_stream_rejected(self):
        for key, value in (("pc_arrival_time", 100), ("time_basis", "pc_arrival_us"), ("sequence", True), ("sequence", -1), ("sequence", 2 ** 64)):
            with self.subTest(key=key, value=value):
                packet = copy.deepcopy(self.packet)
                packet[key] = value
                with self.assertRaises(TelemetryError):
                    validate_packet(packet)
        with self.assertRaises(TelemetryError):
            validate_stream([])


if __name__ == "__main__":
    unittest.main()
