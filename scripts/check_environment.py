"""Read TI installation facts; write the evidence only under this project."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def inspect_environment():
    packages = {}
    for name in ("tinyml_modelmaker", "tinyml_modelzoo", "tinyml_tinyverse", "tinyml_torchmodelopt", "torch", "onnx", "onnxruntime", "tvm", "ti-mcu-nnc"):
        try:
            dist = importlib.metadata.distribution(name)
            packages[name] = {"version": dist.version, "location": str(dist.locate_file(""))}
        except importlib.metadata.PackageNotFoundError:
            packages[name] = {"version": None}
    candidates = [
        ROOT / ".tools/ti-cgt-c2000_25.11.1.LTS/bin/cl2000.exe",
        Path.home() / "bin/ti-cgt-c2000_25.11.1.LTS/bin/cl2000.exe",
        Path("C:/ti/ccs/tools/compiler/ti-cgt-c2000_25.11.1.LTS/bin/cl2000.exe"),
    ]
    found = shutil.which("cl2000")
    if found:
        candidates.insert(0, Path(found))
    if os.environ.get("C2000_CG_ROOT"):
        candidates.insert(0, Path(os.environ["C2000_CG_ROOT"]) / "bin/cl2000.exe")
    for base in (ROOT / ".tools", Path("C:/ti"), Path("C:/Program Files/Texas Instruments"), Path.home() / "ti"):
        if base.exists():
            candidates.extend(base.rglob("cl2000.exe"))
    compiler = next((p.resolve() for p in candidates if p.is_file()), None)
    compiler_version = None
    if compiler:
        result = subprocess.run([str(compiler), "--compiler_revision"], text=True, capture_output=True)
        compiler_version = (result.stdout + result.stderr).strip()
    source = ROOT.parent / "ece3906test/MotorsData_rev.xlsx"
    return {
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "packages": packages,
        "source_dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
        "cl2000": str(compiler) if compiler else None, "compiler_version": compiler_version,
        "compiler_candidates_checked": sorted(set(str(p) for p in candidates)),
        "board_execution": "not_verified",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="logs/environment.json")
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    out.relative_to(ROOT)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = inspect_environment()
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
