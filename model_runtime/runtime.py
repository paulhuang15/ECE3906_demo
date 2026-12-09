from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

_PROJECT = Path(__file__).resolve().parents[1]
for _key, _relative in {"TEMP":"tmp", "TMP":"tmp", "TMPDIR":"tmp", "MPLCONFIGDIR":"matplotlib",
                        "TORCH_HOME":"torch", "TEST_DATA_ROOT_PATH":"tvm_test_data",
                        "TVM_TEST_DATA_ROOT_PATH":"tvm_test_data", "HF_HOME":"huggingface"}.items():
    _folder = _PROJECT/".cache"/_relative
    _folder.mkdir(parents=True, exist_ok=True)
    os.environ[_key] = str(_folder)
os.environ["XDG_CACHE_HOME"] = str(_PROJECT/".cache")
os.environ["TOPHUB_LOCATION"] = "NONE"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
tempfile.tempdir = str(_PROJECT/".cache/tmp")
import numpy as np


class ContractError(ValueError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_session(path, cache_dir, encrypted=True):
    """TI's loader mutates its input. Use a unique disposable copy, once/session.

    A finally block removes the working copy even if loading fails between TI's
    decrypt and encrypt operations. Published models are never passed to it.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="onnx-", dir=cache_dir) as working:
        copy = Path(working) / "model.onnx"
        shutil.copyfile(path, copy)
        if encrypted:
            from tinyml_tinyverse.references.common.test_onnx_base import load_onnx_model
            session, input_name, output_name = load_onnx_model(str(copy), generic_model=False)
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise ContractError("TI 官方加载器未创建纯 CPU 会话；需要验证该运行时后才能启用。")
        else:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(copy), sess_options=options, providers=["CPUExecutionProvider"])
            input_name, output_name = session.get_inputs()[0].name, session.get_outputs()[0].name
    return session, input_name, output_name


def preprocess(current_A, manifest, sample_rate_hz=100):
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, (int, float)) or not math.isfinite(sample_rate_hz):
        raise ContractError("采样率必须是有限数值。")
    if abs(sample_rate_hz - manifest["sample_rate_hz"]) > 1e-6:
        raise ContractError(f"当前模型要求 {manifest['sample_rate_hz']} Hz，不自动重采样。")
    try:
        current = np.asarray(current_A, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ContractError("电流必须为数值数组。") from error
    if current.ndim != 1 or len(current) != manifest["window_samples"]:
        raise ContractError(f"预测必须提交恰好 {manifest['window_samples']} 个电流采样点。")
    if not np.isfinite(current).all() or np.max(np.abs(current)) > 1e6:
        raise ContractError("电流包含 NaN/Inf 或超出支持的数值范围；请检查单位。")
    # Identity in physical amperes. No window-dependent or future normalization.
    fitted = manifest.get("fitted_parameters", {})
    current = (current - fitted.get("offset_A", 0.0)) / fitted.get("scale_A", 1.0)
    tensor = current.astype(np.float32).reshape(manifest["input_shape"])
    if not np.isfinite(tensor).all():
        raise ContractError("输入预处理产生非有限数值。")
    return tensor


def decode(raw, manifest, backend):
    output = np.asarray(raw).reshape(-1).astype(np.float64)
    classes = manifest["class_names"]
    if output.shape != (len(classes),) or not np.isfinite(output).all():
        raise ContractError("模型输出形状或数值不符合契约。")
    config = manifest["backends"][backend]["output_decode"]
    if config["kind"] == "affine_quantized_logits":
        scale = np.asarray(config["scale"], dtype=np.float64)
        zero = np.asarray(config["zero_point"], dtype=np.float64)
        logits = (output - zero) * scale
    elif config["kind"] == "float_logits":
        logits = output
    else:
        raise ContractError("未验证的输出解码格式。")
    if not np.isfinite(logits).all():
        raise ContractError("输出解码失败。")
    score = np.exp(logits - np.max(logits))
    score /= score.sum()
    index = int(np.argmax(logits))
    return {"raw_output": output.tolist(), "decoded_logits": logits.tolist(),
            "class_index": index, "class_name": classes[index],
            "scores": dict(zip(classes, score.tolist()))}


class Runtime:
    def __init__(self, root):
        self.root = Path(root).resolve()
        active = read_json(self.root / "artifacts" / "active_model.json")
        self._active_hash = sha256(self.root / "artifacts" / "active_model.json")
        self.artifact_dir = (self.root / active["artifact_dir"]).resolve()
        if not self.artifact_dir.is_relative_to(self.root / "artifacts"):
            raise ContractError("模型目录超出 artifacts。")
        self.manifest = read_json(self.artifact_dir / "manifest.json")
        self._manifest_hash = sha256(self.artifact_dir / "manifest.json")
        self.report = read_json(self.artifact_dir / "report.json")
        self.deployment_status = read_json(self.artifact_dir / "deployment_status.json")
        self.sessions = {}
        self.errors = {}
        self.lock = threading.RLock()
        self.check_integrity()
        for backend, spec in self.manifest["backends"].items():
            try:
                path = self.artifact_dir / spec["path"]
                loaded = load_session(path, self.root / ".cache" / "runtime", spec.get("encrypted", True))
                shape = loaded[0].get_inputs()[0].shape
                if shape != self.manifest["input_shape"]:
                    raise ContractError(f"实际 ONNX 输入 {shape} 与 manifest 不同。")
                self.sessions[backend] = loaded
            except Exception as error:
                self.errors[backend] = str(error)
        if not self.sessions:
            raise ContractError(f"没有可用模型运行时：{self.errors}")

    def check_integrity(self):
        failures = []
        if sha256(self.root / "artifacts" / "active_model.json") != self._active_hash:
            failures.append("active_model.json 已改变，需要重启服务")
        if sha256(self.artifact_dir / "manifest.json") != self._manifest_hash:
            failures.append("manifest.json 已改变")
        for relative, expected in self.manifest["artifact_hashes"].items():
            path = (self.artifact_dir / relative).resolve()
            if not path.is_relative_to(self.artifact_dir) or not path.is_file() or sha256(path) != expected:
                failures.append(relative)
        for relative, expected in self.manifest.get("external_hashes", {}).items():
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root) or not path.is_file() or sha256(path) != expected:
                failures.append(relative)
        if failures:
            raise ContractError("产物哈希改变，模型和验证报告已失效，请重建并重启：" + ", ".join(failures))
        return True

    def backends(self):
        self.check_integrity()
        labels = {"ti_quant_pc": "TI TINPU 8-bit · 电脑参考推理", "ti_float_pc": "TI 浮点 · 电脑推理"}
        values = [{"id": key, "label": labels[key], "available": key in self.sessions,
                   "reason": self.errors.get(key), "execution_location": "PC CPU · ONNX Runtime"}
                  for key in ("ti_quant_pc", "ti_float_pc")]
        values.append({"id": "ti_npu_board", "label": "F28P55 NPU · 开发板", "available": False,
                       "reason": "尚无目标板输出、烧录和固定向量核对证据。", "execution_location": "target_board"})
        return {"model_id": self.manifest["model_id"], "default_backend": "ti_quant_pc" if "ti_quant_pc" in self.sessions else "ti_float_pc", "backends": values}

    def predict(self, current_A, sample_rate_hz=100, backend="ti_quant_pc", end_index=None):
        self.check_integrity()
        if backend not in self.sessions:
            raise ContractError("该后端不可用：" + self.errors.get(backend, str(backend)))
        if end_index is None:
            end_index = self.manifest["window_samples"] - 1
        if isinstance(end_index, bool) or not isinstance(end_index, int) or end_index < self.manifest["window_samples"] - 1:
            raise ContractError("窗口结束采样序号无效（从 0 开始）。")
        tensor = preprocess(current_A, self.manifest, sample_rate_hz)
        session, input_name, output_name = self.sessions[backend]
        with self.lock:
            started = time.perf_counter()
            output = session.run([output_name], {input_name: tensor})[0]
            elapsed = (time.perf_counter() - started) * 1000
        result = decode(output, self.manifest, backend)
        baseline = self.manifest.get("baseline", {})
        mean = float(np.mean(current_A))
        threshold = baseline.get("threshold_A")
        result.update({"model_id": self.manifest["model_id"], "backend": backend,
                       "execution_location": "PC CPU · ONNX Runtime", "source": "live",
                       "runtime": "onnxruntime.CPUExecutionProvider", "end_index": end_index,
                       "score_semantics": self.manifest["score_semantics"], "pc_inference_ms": elapsed,
                       "baseline": {"class_name": ("loaded" if mean >= threshold else "no_load") if threshold is not None else None,
                                    "mean_current_A": mean, "threshold_A": threshold}})
        return result
