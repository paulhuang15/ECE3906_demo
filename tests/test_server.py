"""HTTP integration tests against the published TI model, never a simulated model.

Run after packaging: python -B -m unittest discover -s tests -p test_server.py
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
from pathlib import Path
import sys
import threading
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ServerIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "artifacts" / "active_model.json").exists():
            raise unittest.SkipTest("A real published model is required; package artifacts first.")
        from serve import create_server
        cls.server = create_server(0, ROOT)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.port = cls.server.server_port
        cls.runtime = cls.server.runtime
        cls.data = cls.request("GET", "/api/data")[1]
        cls.record = cls.data["records"][0]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join(timeout=5)

    @classmethod
    def request(cls, method, route, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=60)
        if body is not None and not isinstance(body, (str, bytes)):
            body = json.dumps(body, allow_nan=False).encode()
        actual_headers = {"Content-Type": "application/json"} if body is not None else {}
        actual_headers.update(headers or {})
        connection.request(method, route, body=body, headers=actual_headers)
        response = connection.getresponse()
        raw = response.read()
        value = json.loads(raw) if "application/json" in response.getheader("Content-Type", "") else raw
        result = response.status, value
        connection.close()
        return result

    @classmethod
    def upload(cls, values=None, *, voltage=False, ms=False):
        record = cls.record
        values = record["current_A"] if values is None else values
        lines = ["time,current_A" + (",voltage_V" if voltage else "")]
        for i, value in enumerate(values):
            row = [str(i * 10 if ms else i / 100), repr(value)]
            if voltage:
                row.append(repr(record["voltage_V"][i]))
            lines.append(",".join(row))
        raw = "\n".join(lines).encode()
        return {"filename": "real-current.csv", "content_base64": base64.b64encode(raw).decode(),
                "time_column": "0", "current_column": "1", "time_unit": "ms" if ms else "s",
                "current_unit": "A", "voltage_column": "2" if voltage else None,
                "backend": "ti_quant_pc"}

    def test_static_and_versioned_data(self):
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("TI 模型".encode(), html)
        self.assertEqual(self.data["manifest"]["model_id"], self.runtime.manifest["model_id"])
        self.assertEqual({record["split"] for record in self.data["records"]}, {"test", "transfer_test"})
        self.assertEqual(self.data["manifest"]["class_names"], ["loaded", "no_load"])
        status, health = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["integrity"])

    def test_backend_provenance_and_board_disabled(self):
        status, info = self.request("GET", "/api/backends")
        self.assertEqual(status, 200)
        self.assertEqual(info["default_backend"], "ti_quant_pc")
        backends = {entry["id"]: entry for entry in info["backends"]}
        self.assertTrue(backends["ti_quant_pc"]["available"])
        self.assertFalse(backends["ti_npu_board"]["available"])
        status, error = self.request("POST", "/api/predict", {"current_A": self.record["current_A"][:128], "backend": "ti_npu_board"})
        self.assertEqual(status, 503)
        self.assertIn("error", error)

    def test_live_result_matches_direct_runtime(self):
        current = self.record["current_A"][:128]
        for backend in ("ti_quant_pc", "ti_float_pc"):
            expected = self.runtime.predict(current, backend=backend, end_index=127)
            status, result = self.request("POST", "/api/predict", {"current_A": current, "backend": backend, "end_index": 127})
            self.assertEqual(status, 200)
            for field in ("model_id", "backend", "class_name", "class_index", "scores", "raw_output", "end_index"):
                self.assertEqual(result[field], expected[field], field)
            self.assertEqual(result["source"], "live")
            self.assertIn("PC", result["execution_location"])
            self.assertGreaterEqual(result["pc_inference_ms"], 0)
            self.assertGreaterEqual(result["request_processing_ms"], result["pc_inference_ms"])

    def test_current_only_preview_and_import_matches_live_windows(self):
        report_before = json.dumps(self.runtime.report, sort_keys=True)
        body = self.upload(ms=True)
        status, preview = self.request("POST", "/api/import/preview", body)
        self.assertEqual(status, 200)
        self.assertEqual(len(preview["columns"]), 2)
        self.assertEqual(preview["row_count"], 140)
        status, result = self.request("POST", "/api/import/run", body)
        self.assertEqual(status, 200, result)
        record = result["record"]
        self.assertEqual(record["split"], "imported")
        self.assertIsNone(record["class_name"])
        self.assertNotIn("voltage_V", record)
        self.assertEqual([prediction["end_index"] for prediction in record["predictions"]], [127, 137])
        for prediction in record["predictions"]:
            end = prediction["end_index"]
            expected = self.runtime.predict(self.record["current_A"][end-127:end+1], end_index=end)
            self.assertEqual(prediction["scores"], expected["scores"])
            self.assertEqual(prediction["class_name"], expected["class_name"])
        self.assertEqual(json.dumps(self.runtime.report, sort_keys=True), report_before)
        self.assertFalse(result["meta"]["resampled"])
        self.assertFalse(result["meta"]["trained"])

    def test_voltage_is_optional_and_never_changes_model_input(self):
        _, without = self.request("POST", "/api/import/run", self.upload())
        status, with_voltage = self.request("POST", "/api/import/run", self.upload(voltage=True))
        self.assertEqual(status, 200)
        self.assertEqual(len(with_voltage["record"]["voltage_V"]), 140)
        self.assertEqual([p["scores"] for p in without["record"]["predictions"]],
                         [p["scores"] for p in with_voltage["record"]["predictions"]])
        # JSON numeric column index 0 is valid, including for the optional channel.
        lines = ["voltage_V,time,current_A"]
        lines.extend(f"{voltage!r},{i/100!r},{current!r}" for i, (voltage, current) in
                     enumerate(zip(self.record["voltage_V"], self.record["current_A"])))
        first_column = {**self.upload(), "content_base64": base64.b64encode("\n".join(lines).encode()).decode(),
                        "time_column": 1, "current_column": 2, "voltage_column": 0}
        status, reordered = self.request("POST", "/api/import/run", first_column)
        self.assertEqual(status, 200)
        self.assertEqual(reordered["record"]["voltage_V"], self.record["voltage_V"])
        self.assertEqual([p["scores"] for p in reordered["record"]["predictions"]],
                         [p["scores"] for p in without["record"]["predictions"]])

    def test_rejects_invalid_inputs_without_predictions(self):
        normal = self.record["current_A"][:128]
        invalid = [{"current_A": normal[:-1]}, {"current_A": normal, "sample_rate_hz": 200},
                   {"current_A": normal, "end_index": 0}, {"current_A": ["oops"] * 128},
                   {"current_A": normal, "backend": "not-a-backend"}]
        for body in invalid:
            status, result = self.request("POST", "/api/predict", body)
            self.assertEqual(status, 400, body)
            self.assertIn("error", result)
            self.assertNotIn("class_name", result)
        status, result = self.request("POST", "/api/predict", '{"current_A":[NaN]}')
        self.assertEqual(status, 400)
        status, result = self.request("POST", "/api/import/run", self.upload(normal[:-1]))
        self.assertEqual(status, 400)

    def test_report_is_new_model_with_independent_splits(self):
        status, report = self.request("GET", "/api/report")
        self.assertEqual(status, 200)
        self.assertEqual(report["model_id"], self.runtime.manifest["model_id"])
        for split in ("test", "transfer_test"):
            rows = {entry["backend"]: entry for entry in report["metrics"] if entry["split"] == split}
            self.assertEqual(set(rows), {"ti_quant_pc", "ti_float_pc", "current_threshold"})
            for row in rows.values():
                self.assertEqual(sum(sum(line) for line in row["window"]["confusion_matrix"]), row["window"]["n"])
                self.assertEqual(set(row["window"]["recall"]), {"loaded", "no_load"})

    def test_local_only_and_static_allowlist(self):
        status, _ = self.request("GET", "/api/data", headers={"Host": "attacker.invalid"})
        self.assertEqual(status, 403)
        status, _ = self.request("POST", "/api/predict", {"current_A": []}, headers={"Origin": "https://attacker.invalid"})
        self.assertEqual(status, 403)
        for path in ("/../serve.py", "/serve.py", "/artifacts/active_model.json"):
            status, _ = self.request("GET", path)
            self.assertEqual(status, 404)
        status, _ = self.request("POST", "/api/predict", "{}", headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)


if __name__ == "__main__":
    unittest.main()
