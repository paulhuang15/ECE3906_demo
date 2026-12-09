"""Package a frozen TI run and independently evaluate held-out experiments.

No training/model selection is performed here. Motor B is evaluated only after
the model and all preprocessing/decoding parameters have been frozen.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("TEMP", str(ROOT / ".cache/tmp"))
os.environ.setdefault("TMP", str(ROOT / ".cache/tmp"))
from model_runtime.runtime import decode, load_session, preprocess, read_json, sha256
import numpy as np


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def metrics(truth, predicted):
    matrix = np.zeros((2, 2), dtype=int)
    for y, p in zip(truth, predicted):
        matrix[y, p] += 1
    recall = np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
    return {"n": len(truth), "accuracy": float(np.trace(matrix) / max(len(truth), 1)),
            "balanced_accuracy": float(recall.mean()), "confusion_matrix": matrix.tolist(),
            "recall": {"loaded": float(recall[0]), "no_load": float(recall[1])}}


def window_rows(records, window=128, stride=10):
    return [{"run_id": r["run_id"], "split": r["split"], "start_index": start,
             "end_index": start + window - 1, "class_index": r["class_index"],
             "current_A": r["current_A"][start:start + window]}
            for r in records for start in range(0, len(r["current_A"]) - window + 1, stride)]


def select_baseline(rows):
    train = sorted(set(float(np.mean(r["current_A"])) for r in rows if r["split"] == "train"))
    candidates = [train[0] - 1e-6] + [(a+b)/2 for a,b in zip(train,train[1:])] + [train[-1]+1e-6]
    val = [r for r in rows if r["split"] == "validation"]
    truth = [r["class_index"] for r in val]
    evaluated = []
    for threshold in candidates:
        scores = metrics(truth, [0 if np.mean(r["current_A"]) >= threshold else 1 for r in val])
        evaluated.append((scores["balanced_accuracy"], scores["accuracy"], -threshold, threshold, scores))
    best = max(evaluated)
    return {"method": "mean_current_threshold", "threshold_A": best[3], "candidate_source": "train window means",
            "selection_split": "validation", "selection_metric": "balanced_accuracy_then_accuracy_then_lower_threshold",
            "validation": best[4], "input_signals": ["current_A"], "window_samples": 128, "stride_samples": 10}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Directory containing training/base, training/quantization and compilation")
    parser.add_argument("--status", required=True, help="TI launcher status JSON")
    parser.add_argument("--decode", required=True, help="Verified quantization metadata JSON: scale,zero_point,evidence")
    parser.add_argument("--model-id", required=True)
    args = parser.parse_args()
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.model_id):
        raise ValueError("Invalid model id")
    run_dir = Path(args.run_dir).resolve()
    run_dir.relative_to(ROOT)
    status_path = Path(args.status).resolve()
    status_path.relative_to(ROOT)
    quant_decode = read_json(args.decode)
    if quant_decode.get("model_sha256") != sha256(run_dir/"training/quantization/model.onnx"):
        raise ValueError("Output decode metadata belongs to a different quantized model")
    source_status = read_json(status_path)
    if Path(source_status["run_root"]).resolve() != run_dir:
        raise ValueError("Status belongs to a different run")
    if source_status["config_sha256"] != sha256(source_status["config_path"]):
        raise ValueError("Expanded training config changed since execution")
    if any(source_status["stages"].get(stage) != "passed" for stage in ("float_training","tinpu_qat")):
        raise ValueError("TI float training and quantization have not passed")
    isolation_path=run_dir/"training/quantization/validation_observer_isolation.json"
    isolation=read_json(isolation_path)
    if not isolation.get("unchanged_observer_buffers") or isolation.get("validation_passes",0)<=0:
        raise ValueError("Training-only QAT observer isolation is not verified")
    scale = float(quant_decode["scale"])
    if not np.isfinite(scale) or scale <= 0 or not quant_decode.get("evidence"):
        raise ValueError("Quantized output decoding requires a measured positive scale and evidence")
    out = ROOT / "artifacts" / args.model_id
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite model version: {out}")
    out.mkdir(parents=True)
    for source, destination in [(run_dir/"training/base/model.onnx", "float.onnx"),
                                (run_dir/"training/quantization/model.onnx", "quant.onnx")]:
        shutil.copyfile(source, out/destination)
    shutil.copyfile(args.decode, out/"quantization.json")
    shutil.copyfile(isolation_path,out/"validation_observer_isolation.json")
    source_status = read_json(status_path)
    shutil.copyfile(status_path, out/"ti_pipeline_status.json")
    shutil.copyfile(source_status["config_path"], out/"effective_config.yaml")
    dataset = read_json(ROOT/"data/dataset_manifest.json")
    records_data = read_json(ROOT/"data/records.json")
    records = records_data["records"]
    classes = records_data["class_names"]
    if classes != ["loaded", "no_load"]:
        raise ValueError("Unexpected TI class map")
    rows = window_rows(records)
    baseline = select_baseline(rows)
    quant_spec = {"kind": "affine_quantized_logits", "scale": scale, "zero_point": quant_decode["zero_point"], "evidence": "quantization.json"}
    manifest = {"schema_version": 1, "model_id": args.model_id, "task_id": "public_motor_load",
        "source_run_id": source_status["run_name"], "model_name": "CLS_1k_NPU", "target_device": "F28P55",
        "tool_versions": read_json(ROOT/"logs/environment.json") if (ROOT/"logs/environment.json").exists() else {},
        "dataset_hash": sha256(ROOT/"data/dataset_manifest.json"), "records_hash": sha256(ROOT/"data/records.json"),
        "split_hash": sha256(ROOT/"data/split_manifest.json"),
        "config_hash": source_status["config_sha256"], "class_names": classes,
        "class_to_index": records_data["class_to_index"], "score_semantics": "未校准的空载/带载模型分数；量化整数按实际输出 scale 解码后 softmax；不表示夹物概率或危险程度。",
        "decision_rule": "argmax decoded logits; tie chooses TI class index 0",
        "input_signals": ["current_A"], "signal_units": {"current_A": "A", "voltage_V": "V (display only)"},
        "sample_rate_hz": 100, "window_samples": 128, "stride_samples": 10,
        "preprocessing_version": "raw_current_causal_128_stride10_v1", "fitted_parameters": {},
        "input_layout": "NCHW", "input_shape": [1,1,128,1], "input_dtype": "float32",
        "quantization_mode": "TINPU_QAT_fixed_8bit", "weight_bits": 8, "activation_bits": 8,
        "quantization_parameters": quant_decode, "output_names": {}, "output_dtype": {}, "output_decode": quant_spec,
        "available_backends": ["ti_quant_pc", "ti_float_pc"], "execution_location": "PC CPU · ONNX Runtime",
        "baseline": baseline, "backends": {
            "ti_float_pc": {"path": "float.onnx", "encrypted": True, "output_decode": {"kind": "float_logits"}},
            "ti_quant_pc": {"path": "quant.onnx", "encrypted": True, "output_decode": quant_spec}},
        "external_hashes": {"data/records.json":sha256(ROOT/"data/records.json"),
                            "data/split_manifest.json":sha256(ROOT/"data/split_manifest.json"),
                            "data/loader_verification.json":sha256(ROOT/"data/loader_verification.json")},
        "artifact_hashes": {}}
    import onnx
    for spec in manifest["backends"].values():
        try:
            onnx.load(str(out/spec["path"]))
            spec["encrypted"]=False
        except Exception:
            spec["encrypted"]=True
    sessions = {key: load_session(out/spec["path"], ROOT/".cache/evaluate", spec["encrypted"]) for key,spec in manifest["backends"].items()}
    for key,(session,input_name,output_name) in sessions.items():
        if session.get_inputs()[0].shape != manifest["input_shape"]:
            raise ValueError(f"{key} unexpected input {session.get_inputs()[0].shape}")
        manifest["output_names"][key] = output_name
        manifest["output_dtype"][key] = session.get_outputs()[0].type
        for row in rows:
            tensor = preprocess(row["current_A"], manifest)
            raw = session.run([output_name], {input_name: tensor})[0]
            row[key] = decode(raw, manifest, key)
    official_vectors = (run_dir/"training/quantization/golden_vectors/test_vector.c").read_text()
    official_inputs = re.findall(r'float model_test_input\[\d+\]\s*=\s*\{([^}]+)\}', official_vectors)
    official_outputs = re.findall(r'int8_t golden_output\[\d+\]\s*=\s*\{([^}]+)\}', official_vectors)
    if not official_inputs or len(official_inputs) != len(official_outputs):
        raise ValueError("TI training golden vector layout is not recognized; verify manually")
    session, input_name, output_name = sessions["ti_quant_pc"]
    official_max_error = 0.0
    for current_text, output_text in zip(official_inputs, official_outputs):
        current = [float(x.strip()) for x in current_text.split(',') if x.strip()]
        expected = np.array([float(x.strip()) for x in output_text.split(',') if x.strip()])
        actual = session.run([output_name],{input_name:preprocess(current,manifest)})[0].reshape(-1)
        error = float(np.max(np.abs(actual-expected)))
        official_max_error = max(official_max_error,error)
        if error != 0:
            raise ValueError(f"TI exported golden integer output differs from ONNX by {error}; investigate before delivery")
    (out/"golden_vectors").mkdir(exist_ok=True)
    shutil.copyfile(run_dir/"training/quantization/golden_vectors/test_vector.c",out/"golden_vectors/ti_test_vector.c")
    shutil.copyfile(run_dir/"training/quantization/golden_vectors/user_input_config.h",out/"golden_vectors/user_input_config.h")
    for row in rows:
        row["current_threshold"] = {"class_index": 0 if np.mean(row["current_A"]) >= baseline["threshold_A"] else 1}
    entries = []
    for split in ("train", "validation", "test", "transfer_test"):
        selected = [r for r in rows if r["split"] == split]
        for backend in ("ti_float_pc", "ti_quant_pc", "current_threshold"):
            ids = sorted(set(r["run_id"] for r in selected))
            run_truth, run_pred = [], []
            for run_id in ids:
                windows = [r for r in selected if r["run_id"] == run_id]
                run_truth.append(windows[0]["class_index"])
                if backend == "current_threshold":
                    avg = np.mean([np.mean(r["current_A"]) for r in windows])
                    run_pred.append(0 if avg >= baseline["threshold_A"] else 1)
                else:
                    avg = np.mean([[r[backend]["scores"][c] for c in classes] for r in windows], axis=0)
                    run_pred.append(int(np.argmax(avg)))
            entries.append({"split": split, "backend": backend,
                "window": metrics([r["class_index"] for r in selected], [r[backend]["class_index"] for r in selected]),
                "run": metrics(run_truth,run_pred)})
    heldout = [r for r in rows if r["split"] in ("test", "transfer_test")]
    report = {"schema_version": 1, "model_id": args.model_id, "task_id": manifest["task_id"],
        "created_at": datetime.now(timezone.utc).isoformat(), "class_names": classes, "metrics": entries,
        "counts": {split: {"runs":len({r['run_id'] for r in rows if r['split']==split}), "windows":sum(r['split']==split for r in rows)} for split in ("train","validation","test","transfer_test")},
        "baseline": baseline, "run_aggregation": "mean decoded softmax scores over complete windows; threshold baseline averages same window means",
        "quantization_comparison": {"heldout_windows": len(heldout), "class_disagreements":sum(r["ti_float_pc"]["class_index"]!=r["ti_quant_pc"]["class_index"] for r in heldout)},
        "ti_exported_golden_verification": {"vectors":len(official_inputs),"max_raw_output_error":official_max_error,"status":"passed"},
        "limitations": ["公开数据只有负载标签，不是夹物识别测试。", "重叠窗口不是独立实验。",
            "128 点在 100 Hz 下为 1.28 秒历史长度，不等于实测事件响应时延。", "发布方原始滤波的因果性未经核实。", "没有板端执行、RAM/Flash、机械动作或时延实测。"],
        "error_cases": [{k:r[k] for k in ("run_id","split","start_index","end_index","class_index","ti_quant_pc")} for r in heldout if r["ti_quant_pc"]["class_index"]!=r["class_index"]]}
    # Golden vectors cover both classes, near decision boundary and observed extremes.
    selected = []
    for index in range(2):
        selected.append(next(r for r in heldout if r["class_index"] == index))
    selected += sorted(heldout, key=lambda r:abs(r["ti_quant_pc"]["scores"]["loaded"]-.5))[:4]
    selected += [min(heldout,key=lambda r:min(r["current_A"])), max(heldout,key=lambda r:max(r["current_A"]))]
    unique = {(r["run_id"],r["start_index"]):r for r in selected}
    golden = {"model_id": args.model_id, "comparison": "same quant ONNX path: exact float32 input and integer-valued output; board tolerance not yet established",
              "vectors": [{"run_id":r["run_id"],"end_index":r["end_index"],"current_A":r["current_A"],
                "input_float32":preprocess(r["current_A"],manifest).reshape(-1).tolist(),
                "ti_quant_pc":r["ti_quant_pc"],"ti_float_pc":r["ti_float_pc"]} for r in unique.values()]}
    compile_state = source_status["stages"].get("npu_compilation", "not_verified")
    if compile_state != "passed":
        compile_state = "blocked" if not (run_dir/"compilation/artifacts/mod.a").exists() else "failed"
    valid_model = all(min(e["window"]["recall"].values()) > 0 for e in entries if e["backend"]=="ti_quant_pc" and e["split"] in ("validation","test","transfer_test"))
    deployment = {"schema_version":1,"model_id":args.model_id,"target_device":"F28P55",
        "stage_status": {"A1":"passed", "A2":"passed", "A3":compile_state, "A4":"not_verified", "A5":"passed" if valid_model else "failed", "A6":"not_verified", "A7":"not_verified", "B1":"not_verified", "B2":"not_verified", "B3":"not_started", "B4":"not_started", "B5":"not_started"},
        "compilation": {"status":compile_state,"source_status":str(status_path.relative_to(ROOT)), "target":"c, ti-npu type=hard skip_normalize=true output_int=true", "library_exists":(run_dir/"compilation/artifacts/mod.a").exists()},
        "board_execution":"not_verified", "hardware_measurements":{"inference_ms":None,"ram_bytes":None,"flash_bytes":None,"event_response_ms":None},
        "evidence":{"run_dir":str(run_dir.relative_to(ROOT)),"source_status":str(status_path.relative_to(ROOT)),"source_status_sha256":sha256(status_path)}}
    manifest["stage_status"] = deployment["stage_status"]
    if compile_state == "passed":
        from package_deployment import attach_compilation
        manifest,deployment=attach_compilation(out,run_dir,source_status,manifest,deployment)
    write_json(out/"report.json", report)
    write_json(out/"deployment_status.json", deployment)
    write_json(out/"golden_vectors/vectors.json", golden)
    write_json(out/"window_predictions.json", [{k:v for k,v in r.items() if k != "current_A"} for r in rows])
    for path in out.rglob("*"):
        if path.is_file():
            manifest["artifact_hashes"][path.relative_to(out).as_posix()] = sha256(path)
    write_json(out/"manifest.json",manifest)
    write_json(ROOT/"artifacts/active_model.json",{"model_id":args.model_id,"artifact_dir":out.relative_to(ROOT).as_posix()})
    print(json.dumps({"model_id":args.model_id,"metrics":entries,"stage_status":deployment["stage_status"]},indent=2))


if __name__ == "__main__":
    main()
