"""Compile an existing fixed-8 TINPU export for F28P55 without retraining."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from run_ti import ROOT, environment, inside, sha256


def short_path(path):
    path = str(Path(path).resolve())
    if os.name != "nt":
        return path
    buffer = ctypes.create_unicode_buffer(32768)
    if not ctypes.windll.kernel32.GetShortPathNameW(path, buffer, len(buffer)):
        raise OSError(f"Cannot resolve compiler path: {path}")
    return buffer.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--status")
    args = parser.parse_args()
    run = inside(args.run_dir)
    os.environ.update(environment())
    sys.dont_write_bytecode = True
    import yaml
    config = yaml.safe_load((run / "run.yaml").read_text())
    if config["training"]["quantization"] != 2 or config["training"]["auto_quantization"] is not False:
        raise ValueError("Compilation requires the fixed-bitwidth TINPU quantization recipe")
    if any(config["training"][key] != 8 for key in ("quantization_weight_bitwidth", "quantization_activation_bitwidth")):
        raise ValueError("This deployment contract requires 8-bit weights and activations")
    if config["common"]["target_device"] != "F28P55":
        raise ValueError("This compilation entry point targets F28P55")
    compiler = inside(".tools/ti-cgt-c2000_25.11.1.LTS")
    if not (compiler / "bin/cl2000.exe").is_file():
        raise FileNotFoundError(f"C2000 compiler missing at {compiler}")
    compiler_short = short_path(compiler)
    compilation = run / "compilation"
    compilation.mkdir(exist_ok=True)
    frozen_model = run / "training/quantization/model.onnx"
    model_copy = compilation / "model_input.onnx"
    shutil.copy2(frozen_model, model_copy)
    # This is the same hard-NPU target selected by the r1.4 F28P55 preset.
    target = "c, ti-npu type=hard skip_normalize=true output_int=true"
    cross_options = f"--abi=eabi -O3 --opt_for_speed=5 --c99 -v28 -ml -mt --gen_func_subsections --float_support=fpu32 -I{compiler_short}/include -I."
    from tinyml_tinyverse.references.common import compilation as ti_compile
    argv = ["--FILE", str(model_copy), "--output_dir", str(compilation), "--config", str(compilation), "--cross_compiler", compiler_short + "/bin/cl2000.exe", "--cross_compiler_options", cross_options, "--target", target, "--target_c_mcpu", "c28", "--keep_libc_files", "--lis", str(compilation / "run.log"), "--generic-model", "False"]
    compiler_revision = subprocess.check_output([str(compiler / "bin/cl2000.exe"), "--compiler_revision"], text=True).strip()
    evidence = {"target": target, "target_c_mcpu": "c28", "compiler": str(compiler), "compiler_revision": compiler_revision, "arguments": argv, "input_sha256": sha256(frozen_model), "compiled_source_model_sha256": sha256(frozen_model), "status": "running"}
    evidence_path = compilation / "compile_evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    try:
        code = ti_compile.run(ti_compile.get_args_parser().parse_args(argv))
        required = [compilation / "artifacts/mod.a", compilation / "artifacts/tvmgen_default.h"]
        passed = code == 0 and all(p.is_file() and p.stat().st_size for p in required)
        evidence.update(returncode=code, status="passed" if passed else "failed", artifacts={str(p.relative_to(compilation)): sha256(p) for p in compilation.rglob("*") if p.is_file() and p.suffix in (".a", ".h", ".c")})
        if passed:
            header = required[1].read_text()
            if "#define TVMGEN_DEFAULT_TI_NPU\n" not in header:
                raise ValueError("Compiled header does not identify the hardware NPU target")
            parameters = {}
            for name in ("bias", "scale", "shift"):
                match = re.search(r"tvmgen_default_" + name + r"_data\[\].*?= \{([^}]+)\}", header)
                if not match:
                    raise ValueError(f"Compiled input normalization is missing {name}")
                parameters[name] = [float(x) for x in match.group(1).split(",")]
            evidence["compiled_input"] = {"dtype": "int8", "shape": [1, 1, 128, 1], "normalization": parameters, "formula": "clip(((int32_t)((input_float + bias) * scale)) >> shift, -128, 127)", "evidence": "artifacts/tvmgen_default.h"}
            evidence["compiled_output"] = {"dtype": "int8", "shape": [1, 2]}
            evidence["board_execution"] = "not_verified"
            with (compilation / "run.log").open("a") as handle:
                handle.write("\nSUCCESS: ModelMaker - Compilation completed. (Verified retry of official Tinyverse compilation API)\n")
    except Exception as error:
        traceback.print_exc()
        evidence.update(status="failed", error=repr(error))
    finally:
        os.chdir(ROOT)
        evidence["frozen_model_unchanged"] = sha256(frozen_model) == evidence["input_sha256"]
        if not evidence["frozen_model_unchanged"]:
            evidence.update(status="failed", error="Frozen source model changed during compilation")
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    if args.status:
        status_path = inside(args.status)
        status = json.loads(status_path.read_text())
        status["stages"]["npu_compilation"] = evidence["status"]
        status["compilation_evidence"] = str(evidence_path)
        status["status"] = "passed" if all(status["stages"][s] == "passed" for s in ("float_training", "tinpu_qat", "npu_compilation")) else "incomplete"
        status["artifacts"] = {str(p.relative_to(run)): sha256(p) for p in run.rglob("*") if p.is_file() and p.suffix in (".onnx", ".pth", ".a", ".h")}
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    return 0 if evidence["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
