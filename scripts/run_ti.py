"""Run the installed TI pipeline with isolated writes and explicit stage evidence.

The official r1.4 CLI returns zero even when compilation fails, so this launcher
validates success log markers and mandatory artifacts before returning success.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import ctypes
import re
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def inside(path):
    value = (ROOT / path).resolve()
    value.relative_to(ROOT)
    return value


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compilation_evidence(run_root):
    """Summarize real compiler outputs without copying ModelZoo estimates."""
    import yaml
    folder = run_root / "compilation"
    header = (folder / "artifacts/tvmgen_default.h").read_text()
    log = (folder / "run.log").read_text(encoding="utf-8", errors="replace")
    if "#define TVMGEN_DEFAULT_TI_NPU\n" not in header:
        raise RuntimeError("Compiler header does not identify the hardware NPU target")
    params = yaml.safe_load((run_root / "run.yaml").read_text())["compilation"]
    normalization = {}
    for name in ("bias", "scale", "shift"):
        match = re.search(r"tvmgen_default_" + name + r"_data\[\].*?= \{([^}]+)\}", header)
        if not match:
            raise ValueError(f"Compiled input normalization is missing {name}")
        normalization[name] = [float(x) for x in match.group(1).split(",")]
    resource = {}
    for key, label in (("code_bytes", "Code"), ("ro_data_bytes", "RO Data"), ("rw_data_bytes", "RW Data"), ("total_bytes", "Total")):
        matches = re.findall(re.escape(label) + r":\s+(\d+) bytes", log)
        resource[key] = int(matches[-1]) if matches else None
    source_hash = sha256(run_root / "training/quantization/model.onnx")
    return {
        "status": "passed", "target": re.findall(r"Target: (.+)", log)[-1],
        "target_c_mcpu": params["target_c_mcpu"],
        "cross_compiler": params["cross_compiler"], "cross_compiler_options": params["cross_compiler_options"],
        "compiled_source_model_sha256": source_hash, "input_sha256": source_hash,
        "artifacts": {str(p.relative_to(folder)): sha256(p) for p in folder.rglob("*") if p.is_file() and p.suffix in (".a", ".h", ".c")},
        "compiled_input": {"dtype": "int8", "shape": [1, 1, 128, 1], "normalization": normalization, "formula": "clip(((int32_t)((input_float + bias) * scale)) >> shift, -128, 127)", "evidence": "artifacts/tvmgen_default.h"},
        "compiled_output": {"dtype": "int8", "shape": [1, 2]},
        "library_memory_report": resource,
        "memory_report_scope": "compiler static model library sections; not linked firmware totals or board measurements",
        "board_execution": "not_verified",
    }


def environment():
    env = os.environ.copy()
    for key, rel in {"TEMP": ".cache/tmp", "TMP": ".cache/tmp", "MPLCONFIGDIR": ".cache/matplotlib", "TORCH_HOME": ".cache/torch", "XDG_CACHE_HOME": ".cache", "HF_HOME": ".cache/huggingface", "TEST_DATA_ROOT_PATH": ".cache/tvm_test_data"}.items():
        folder = inside(rel)
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOPHUB_LOCATION="NONE")
    local_compiler = inside(".tools/ti-cgt-c2000_25.11.1.LTS")
    if (local_compiler / "bin/cl2000.exe").exists():
        # r1.4 splits compiler options on whitespace, so its -I path needs the
        # Windows short spelling when the user's project directory has spaces.
        buffer = ctypes.create_unicode_buffer(32768)
        if os.name == "nt" and ctypes.windll.kernel32.GetShortPathNameW(str(local_compiler), buffer, len(buffer)):
            env["C2000_CG_ROOT"] = buffer.value
        else:
            env["C2000_CG_ROOT"] = str(local_compiler)
    return env


def child(config_path):
    import yaml
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    from tinyml_modelmaker.run_tinyml_modelmaker import main as official_main
    from tinyml_modelmaker.utils import misc_utils
    def local_dataset_copy(source, destination):
        source, destination = inside(source), inside(destination)
        # ModelMaker's links require Windows privileges. Real local copies preserve
        # exact fixed lists and do not modify the source dataset.
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    misc_utils.make_symlink = local_dataset_copy
    # r1.4 drops observer scales from checkpoint.pth and output_int removes the
    # final dequantizer. Capture the actual export scale before that removal.
    from tinyml_tinyverse.common.utils import utils as ti_utils
    from tinyml_torchmodelopt.quantization.tinpu.quant_utils import TINPUQuantizedReplacementUtils
    original_evaluate = ti_utils.evaluate_classification
    isolation_audit = {"policy": "Only training samples may update QAT observers", "validation_passes": 0, "unchanged_observer_buffers": True}
    def evaluate_without_calibration(model, *pos, **kw):
        # TI r1.4 leaves observers active during early validation epochs. Merely
        # calling eval() does not stop PyTorch FakeQuantize observer updates.
        # _train_mode_setup re-enables observers on the next eligible train epoch.
        observers = [m for m in model.modules() if isinstance(m, torch.ao.quantization.FakeQuantizeBase)]
        if not observers:
            return original_evaluate(model, *pos, **kw)
        model.apply(torch.ao.quantization.disable_observer)
        before = [{k: v.detach().clone() for k, v in m.named_buffers()} for m in observers]
        result = original_evaluate(model, *pos, **kw)
        for m, snapshot in zip(observers, before):
            for key, value in m.named_buffers():
                if not torch.equal(value, snapshot[key]):
                    isolation_audit["unchanged_observer_buffers"] = False
                    raise RuntimeError(f"Validation changed quantization observer buffer: {key}")
        isolation_audit["validation_passes"] += 1
        return result
    ti_utils.evaluate_classification = evaluate_without_calibration
    original_export = ti_utils.export_model
    original_dq = TINPUQuantizedReplacementUtils.from_dq
    export_context = {}
    def capture_dq(self, start, end):
        if export_context and any(node.op == "output" for node in end.users):
            scale, observer_zero_point = self.get_q_params(start, using="prev")
            export_context["decode"] = {
                "scale": float(scale), "zero_point": 0,
                "observer_zero_point": int(observer_zero_point),
                "evidence": "Captured final dequantizer input scale during the same TI ONNX export. TINPU from_qlinear emits signed centered codes; official from_dq_with_dq multiplies by scale without subtracting observer zero point.",
                "weight_bits": self.weight_bw, "activation_bits": self.activation_bw,
                "output_semantics": "signed integer-valued logits transported as float32; logits = raw * scale",
            }
        return original_dq(self, start, end)
    def export_with_metadata(*pos, **kw):
        export_context.clear()
        export_context["active"] = True
        result = original_export(*pos, **kw)
        if int(kw.get("quantization", 0)) == 2:
            metadata = export_context.get("decode")
            if not metadata:
                raise RuntimeError("TINPU output scale capture failed; refusing untracked integer export")
            folder = inside(kw["output_dir"])
            metadata["model_sha256"] = sha256(folder / "model.onnx")
            (folder / "output_decode.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            (folder / "validation_observer_isolation.json").write_text(json.dumps(isolation_audit, indent=2), encoding="utf-8")
        export_context.clear()
        return result
    TINPUQuantizedReplacementUtils.from_dq = capture_dq
    ti_utils.export_model = export_with_metadata
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    print("Launcher: seed uses TI Tinyverse default 42; worker count 0 on Windows; 2 CPU threads.")
    if official_main(config) is False:
        raise RuntimeError("TI ModelMaker rejected the configuration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/motor_load_ti.yaml")
    parser.add_argument("--run-name")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.config)
        return 0
    import yaml
    config_path = inside(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + config_path.stem
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_name):
        raise ValueError("run-name may contain only letters, numbers, underscore and dash")
    project_root = inside(config["common"].get("projects_path", "runs"))
    config["common"]["projects_path"] = project_root.as_posix()
    config["common"]["download_path"] = inside(".cache/downloads").as_posix()
    config["common"]["run_name"] = run_name
    data_root = inside(config["dataset"]["input_data_path"])
    config["dataset"]["input_data_path"] = data_root.as_posix()
    lists = [data_root / "annotations" / f"instances_{split}_list.txt" for split in ("train", "val", "test")]
    for path in lists:
        if not path.is_file() or not path.read_text().strip():
            raise ValueError(f"Mandatory fixed split list missing/empty: {path}; refusing automatic TI split")
    run_root = project_root / config["dataset"]["dataset_name"] / "run" / run_name
    if run_root.exists():
        raise FileExistsError(f"Run already exists, refusing to overwrite: {run_root}")
    log_root = inside("logs")
    log_root.mkdir(parents=True, exist_ok=True)
    effective = log_root / f"{run_name}.config.yaml"
    effective.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    log_path = log_root / f"{run_name}.log"
    status_path = log_root / f"{run_name}.status.json"
    status = {"run_name": run_name, "run_root": str(run_root), "status": "running", "config_path": str(effective), "config_sha256": sha256(effective), "source_config_sha256": sha256(config_path), "split_sha256": {p.name: sha256(p) for p in lists}, "log_path": str(log_path)}
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--child", "--config", str(effective)]
    with log_path.open("w", encoding="utf-8") as output:
        output.write("Command: " + subprocess.list2cmdline(cmd) + "\n")
        output.flush()
        process = subprocess.Popen(cmd, cwd=ROOT, env=environment(), stdout=output, stderr=subprocess.STDOUT)
        code = process.wait()
    training = run_root / "training/base"
    quant = run_root / "training/quantization"
    compilation = run_root / "compilation"
    train_log = (training / "run.log").read_text(encoding="utf-8", errors="replace") if (training / "run.log").exists() else ""
    compile_log = (compilation / "run.log").read_text(encoding="utf-8", errors="replace") if (compilation / "run.log").exists() else ""
    status.update(returncode=code, stages={
        "float_training": "passed" if (training / "model.onnx").is_file() and (training / "checkpoint.pth").is_file() else "failed",
        "tinpu_qat": "passed" if (quant / "model.onnx").is_file() and "SUCCESS: ModelMaker - Training completed." in train_log else "failed",
        "npu_compilation": "passed" if "SUCCESS: ModelMaker - Compilation completed." in compile_log and "ti-npu type=hard" in compile_log and (compilation / "artifacts/mod.a").is_file() else ("failed" if config["compilation"]["enable"] else "not_started"),
        "board_execution": "not_verified",
    })
    status["artifacts"] = {str(p.relative_to(run_root)): sha256(p) for p in run_root.rglob("*") if p.is_file() and p.suffix in (".onnx", ".pth", ".a", ".h")}
    decode_path = quant / "output_decode.json"
    if decode_path.is_file():
        decode = json.loads(decode_path.read_text(encoding="utf-8"))
        decode["at_export_ciphertext_sha256"] = decode["model_sha256"]
        decode["model_sha256"] = sha256(quant / "model.onnx")
        decode_path.write_text(json.dumps(decode, indent=2), encoding="utf-8")
    status["status"] = "passed" if code == 0 and all(status["stages"][k] == "passed" for k in ("float_training", "tinpu_qat", "npu_compilation")) else "incomplete"
    if status["stages"]["npu_compilation"] == "passed":
        try:
            evidence_path = compilation / "compile_evidence.json"
            evidence_path.write_text(json.dumps(compilation_evidence(run_root), indent=2), encoding="utf-8")
            status["compilation_evidence"] = str(evidence_path)
        except Exception as error:
            status["stages"]["npu_compilation"] = "failed"
            status["status"] = "incomplete"
            status["compilation_evidence_error"] = repr(error)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    return 0 if status["status"] == "passed" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
