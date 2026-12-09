"""Local, read-only demo service. Startup never trains or changes model artifacts."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import base64
import binascii
import csv
import io
import json
import logging
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = ((MAX_UPLOAD_BYTES + 2) // 3) * 4 + 64 * 1024
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/favicon.svg": ("favicon.svg", "image/svg+xml")}


def create_server(port: int = 8767, root: Path = ROOT, runtime=None):
    """Bind to loopback only; optional runtime injection supports isolated tests."""
    root = Path(root).resolve()
    # Third-party import caches and temporary decrypted copies stay in this project.
    for name, relative in {"TEMP": ".cache/tmp", "TMP": ".cache/tmp", "TMPDIR": ".cache/tmp",
                           "MPLCONFIGDIR": ".cache/matplotlib", "XDG_CACHE_HOME": ".cache",
                           "TVM_TEST_DATA_ROOT_PATH": ".cache/tvm", "TORCH_HOME": ".cache/torch"}.items():
        location = root / relative
        location.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(location)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    from model_runtime import Runtime
    from model_runtime.import_data import import_record, preview_upload

    runtime = runtime if runtime is not None else Runtime(root)
    records_payload = json.loads((root / "data" / "records.json").read_text(encoding="utf-8"))
    if isinstance(records_payload, list):
        records_payload = {"records": records_payload}
    records = records_payload.get("records", records_payload.get("trials", []))
    if not isinstance(records, list):
        raise ValueError("data/records.json must contain a records list")
    # Only independent test sets are offered as ordinary replay records.
    records = [record for record in records if record.get("split") in {"test", "transfer_test"}]
    record_data = {**records_payload, "records": records, "manifest": runtime.manifest}
    record_data.pop("trials", None)
    import_slots = threading.BoundedSemaphore(2)

    def verify():
        return runtime.check_integrity()

    def backend(body):
        info = runtime.backends()
        selected = body.get("backend", info.get("default_backend"))
        entries = {entry["id"]: entry for entry in info.get("backends", [])}
        if selected not in entries:
            raise ValueError("请选择有效的推理后端。")
        if not entries[selected].get("available"):
            raise RuntimeError(entries[selected].get("reason") or "所选后端不可用。")
        return selected

    def decode_upload(body):
        filename = body.get("filename")
        encoded = body.get("content_base64")
        sheet = body.get("sheet")
        if not isinstance(filename, str) or not filename or len(filename) > 255:
            raise ValueError("请选择有效的数据文件。")
        if not isinstance(encoded, str) or len(encoded) > ((MAX_UPLOAD_BYTES + 2) // 3) * 4:
            raise ValueError("文件不能超过 10 MiB。")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("文件内容无法读取，请重新选择。") from None
        if not data or len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("请选择非空且不超过 10 MiB 的文件。")
        if sheet is not None and (not isinstance(sheet, str) or len(sheet) > 255):
            raise ValueError("工作表名称无效。")
        return data, filename, sheet

    class Handler(BaseHTTPRequestHandler):
        server_version = "MotorLoadLab/2"

        def log_message(self, format, *args):
            logging.info("HTTP %s", format % args)

        def respond(self, status, body, content_type="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, status, value):
            self.respond(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

        def local_request(self):
            """Reject DNS rebinding and cross-origin browser requests."""
            host = self.headers.get("Host", "")
            actual_port = self.server.server_port
            allowed = {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}
            if host not in allowed:
                self.send_json(403, {"error": "只允许本机地址访问。"})
                return False
            origin = self.headers.get("Origin")
            if origin and origin not in {f"http://{item}" for item in allowed}:
                self.send_json(403, {"error": "不接受来自其他网页的请求。"})
                return False
            return True

        def do_GET(self):
            if not self.local_request():
                return
            path = urlsplit(self.path).path
            try:
                if path in STATIC:
                    filename, content_type = STATIC[path]
                    return self.respond(200, (root / "web" / filename).read_bytes(), content_type)
                if path == "/api/data":
                    verify()
                    return self.send_json(200, record_data)
                if path == "/api/manifest":
                    verify()
                    return self.send_json(200, runtime.manifest)
                if path == "/api/health":
                    integrity = verify()
                    return self.send_json(200, {"status": "ready", "model_id": runtime.manifest.get("model_id"),
                                                "integrity": integrity, "backends": runtime.backends()})
                if path == "/api/backends":
                    verify()
                    return self.send_json(200, runtime.backends())
                if path == "/api/report":
                    verify()
                    return self.send_json(200, runtime.report)
                if path == "/api/deployment":
                    verify()
                    return self.send_json(200, runtime.deployment_status)
                if path == "/api/import/example.csv":
                    if not records:
                        raise ValueError("当前没有可下载的真实回放记录。")
                    record = records[0]
                    example = io.StringIO(newline="")
                    writer = csv.writer(example)
                    writer.writerow(["time", "current_A"])
                    writer.writerows(zip(record["time_s"], record["current_A"]))
                    return self.respond(200, example.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8")
                return self.send_json(404, {"error": "接口或文件不存在。"})
            except (ValueError, KeyError) as exc:
                return self.send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                return self.send_json(503, {"error": str(exc)})
            except Exception:
                logging.exception("GET failed: %s", path)
                return self.send_json(503, {"error": "当前产物无法读取或验证，请查看服务日志。"})

        def do_POST(self):
            if not self.local_request():
                return
            path = urlsplit(self.path).path
            if path not in {"/api/predict", "/api/import/preview", "/api/import/run"}:
                return self.send_json(404, {"error": "接口不存在。"})
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                return self.send_json(415, {"error": "请求须使用 application/json。"})
            acquired = False
            started = time.perf_counter()
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("请求须提供明确的 Content-Length。")
                size = int(self.headers.get("Content-Length", "0"))
                limit = MAX_BODY_BYTES if path.startswith("/api/import/") else 128 * 1024
                if not 0 < size <= limit:
                    return self.send_json(413, {"error": "请求内容为空或超出大小限制。"})
                body = json.loads(self.rfile.read(size), parse_constant=lambda value: (_ for _ in ()).throw(ValueError("JSON 不允许 NaN 或 Infinity。")))
                if not isinstance(body, dict):
                    raise ValueError("请求内容须为 JSON 对象。")
                verify()
                if path == "/api/predict":
                    result = runtime.predict(body.get("current_A"), sample_rate_hz=body.get("sample_rate_hz", 100),
                                             backend=backend(body), end_index=body.get("end_index"))
                else:
                    acquired = import_slots.acquire(blocking=False)
                    if not acquired:
                        return self.send_json(429, {"error": "正在处理其他导入，请稍后重试。"})
                    data, filename, sheet = decode_upload(body)
                    if path == "/api/import/preview":
                        result = preview_upload(data, filename, sheet=sheet, manifest=runtime.manifest)
                    else:
                        selected = backend(body)
                        result = import_record(data, filename, manifest=runtime.manifest, sheet=sheet,
                                               time_column=body.get("time_column"), current_column=body.get("current_column"),
                                               voltage_column=body.get("voltage_column"),
                                               time_unit=body.get("time_unit", "s"), current_unit=body.get("current_unit", "A"),
                                               voltage_unit=body.get("voltage_unit", "V"))
                        record = result["record"]
                        window = int(runtime.manifest.get("window_samples", 128))
                        stride = int(runtime.manifest.get("stride_samples", 10))
                        sample_rate = float(runtime.manifest.get("sample_rate_hz", 100))
                        record["predictions"] = [runtime.predict(record["current_A"][end-window+1:end+1],
                                                                 sample_rate_hz=sample_rate, backend=selected, end_index=end)
                                                 for end in range(window-1, len(record["current_A"]), stride)]
                        record["model_id"] = runtime.manifest.get("model_id")
                        record["backend"] = selected
                        result["model_id"] = record["model_id"]
                result["request_processing_ms"] = round((time.perf_counter() - started) * 1000, 3)
                return self.send_json(200, result)
            except (ValueError, TypeError, KeyError, UnicodeError) as exc:
                return self.send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                return self.send_json(503, {"error": str(exc)})
            except Exception:
                logging.exception("POST failed: %s", path)
                return self.send_json(500, {"error": "推理或导入失败，请查看服务日志。"})
            finally:
                if acquired:
                    import_slots.release()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.runtime = runtime
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("port must be between 1 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = create_server(args.port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"TI Motor Load Lab: {url}\nRead-only startup; press Ctrl+C to stop.", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
