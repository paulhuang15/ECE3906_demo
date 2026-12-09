# TI Motor Load Lab

Private course-review repository: [paulhuang15/ECE3906_demo](https://github.com/paulhuang15/ECE3906_demo).

A course project prototype that retrains **TI ModelZoo CLS_1k_NPU**, applies **fixed 8-bit TINPU quantization-aware training (QAT)**, compiles for the **F28P55 hardware NPU**, and runs the exported models in a local browser demo.

The task is **no-load versus loaded motor classification on a public dataset**. The project does not establish pinch detection or a completed automotive anti-pinch system. The included results cover PC inference and target-library compilation; board execution and mechanical control remain unverified.

## Quick start: PC demo

The published `float.onnx` and `quant.onnx` files are unencrypted and run with NumPy and ONNX Runtime on the PC CPU. **The current demo does not require the TI training packages or C2000 compiler.** Python 3.10 is recommended to match the original environment; a compatible Python 3.10+ environment can be selected through `TI_DEMO_PYTHON`.

From the repository root in Windows PowerShell:

```powershell
py -3.10 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:TI_DEMO_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
.\start_demo.ps1
```

The browser opens at **http://127.0.0.1:8767**. Keep the terminal running and press **Ctrl+C** to stop. The environment variable above applies to the current PowerShell session; set it again when using a new terminal.

```powershell
# Use a different port without opening a browser automatically.
.\start_demo.ps1 -Port 8768 -NoBrowser
```

For the original TI environment, use:

```powershell
$env:TI_DEMO_PYTHON = 'C:\ece3906\.conda-ti310\python.exe'
.\start_demo.ps1
```

Without `TI_DEMO_PYTHON`, the launch scripts default to that original absolute Python path. `start_demo.cmd` also starts the demo when the default path or an inherited environment variable is valid. `stop_demo.cmd` stops a managed background preview only when its recorded PID and command line match this project's `serve.py`; a normal terminal launch is stopped with Ctrl+C.

Normal startup loads the saved artifacts without training, changing the data split, or rewriting published models. The default backend, `ti_quant_pc`, executes the TI quantized ONNX export through ONNX Runtime on the PC CPU. `ti_float_pc` provides a floating-point comparison. The board backend remains unavailable pending hardware evidence.

The interface currently uses Chinese labels:

- **Experiment replay (`实验回放`)**: select same-motor or other-motor test records, switch between no-load and loaded examples, play or pause, seek, and inspect the current causal window. Each valid window is evaluated by the service; inference results are not reused from a cache. PC inference time and request time are shown separately.
- **Import data (`导入数据`)**: upload CSV, TSV, or XLSX; map time and current columns and confirm their units. Voltage is optional for display. A two-column example containing real dataset samples can be downloaded from the page. Inputs require 128–20,000 samples at approximately 100 Hz. The importer does not pad, interpolate, or join experiments. Unlabelled imports produce inference only: they do not calculate accuracy, update the published test report, or train the model. Imported data stays in memory.

## Repository contents for review

The repository includes source code, tests, firmware integration documentation, the complete derived `data/` directory, and the current published model:

```text
artifacts/active_model.json
artifacts/motor_load_cls1k_int8_trainonly_v1/
```

The published model directory contains ONNX models, evaluation reports, golden vectors, and the compiled NPU library and its evidence. These files form a set verified by SHA-256 hashes. Keep the entire current model directory and the supplied data together; removing a referenced file or changing its bytes causes the runtime integrity check to fail. This includes `deployment/compile.log` and `deployment/mod.a`, which are part of the published evidence.

Selected evidence under `logs/` is retained for course review: `formal_raw128_v3.log`, its `.config.yaml` and `.status.json`, `environment.json`, `compiler_extraction.json`, `tests_final.log`, `verification_final.log`, and `browser_qa.json`. These records describe checks in the original development environment; they are not a claim of independent reproduction on another computer.

Local tool installations and downloads (`.tools/`), caches (`.cache/`), intermediate training runs (`runs/`), and superseded or incomplete artifact directories are excluded from Git. The original development folder may still contain these files. In particular, old `formal_raw128_v1/v2` runs and `motor_load_cls1k_int8_v1` are superseded by the final train-only version. Training checkpoints and full run history are not included in this review snapshot.

The original workbook and the previous project's split source are external inputs. The existing `ece3906test` project and TI Python installation were used as read-only inputs and were not replaced. Historical absolute paths in evidence files describe the original environment; they do not imply that those dependencies are included here.

## Current model

- **Model ID:** `motor_load_cls1k_int8_trainonly_v1`; source run: `formal_raw128_v3`.
- **Active-model pointer:** `artifacts/active_model.json`.
- **Original tools:** TI Tensorlab components 1.4.0, TI MCU NNC 2.1.2, PyTorch 2.7.1 CPU, and C2000 compiler 25.11.1.LTS.
- **Training:** 100 floating-point epochs followed by 20 TINPU QAT epochs; fixed 8-bit weights and activations, `auto_quantization: false`, seed 42.
- **Input:** raw current in amperes at 100 Hz; a complete causal window of 128 samples, updated every 10 samples. The PC input tensor is `[1, 1, 128, 1] float32`. There is no per-window normalization; the network contains BatchNorm learned during training.
- **TI class order:** `loaded=0`, `no_load=1`. Class indices from the previous model must not be reused.
- **PC quantized output:** integer-valued outputs carried in float32. Decode with `logits = raw * 0.0625`, then apply softmax. Scores are uncalibrated and do not represent pinch probability, danger level, or clamping force.
- **Compilation target:** `c, ti-npu type=hard skip_normalize=true output_int=true`, with `target_c_mcpu=c28`.

The exported ONNX files were inspected and loaded directly; their manifest records `encrypted: false`. The runtime also supports TI's official encrypted-model loader when the necessary TI packages are installed. That path operates on a temporary copy inside the project, leaving the published model unchanged.

## Evaluation

The original fixed experiment split is preserved. Experiments were split before window extraction. **Motor B was excluded from training, quantization calibration, model selection, and threshold selection.**

| Dataset split | Complete experiments | Extracted windows |
|---|---:|---:|
| Training, Motor A | 206 | 412 |
| Validation, Motor A | 68 | 136 |
| Test, Motor A | 79 | 158 |
| Transfer test, Motor B | 401 | 802 |

| Method | Motor A test-window accuracy | Motor B transfer-window accuracy | Experiment accuracy, A / B |
|---|---:|---:|---:|
| Retrained TI floating-point network | 100% (158/158) | 100% (802/802) | 100% / 100% |
| TI 8-bit quantized network | 100% (158/158) | 100% (802/802) | 100% / 100% |
| Mean-current threshold on the same windows | 98.73% (156/158) | 99.75% (800/802) | 100% / 100% |

With class order `[loaded, no_load]`, the quantized confusion matrices are `[[130, 0], [0, 28]]` for Motor A and `[[630, 0], [0, 172]]` for Motor B. Both classes have 100% recall. Floating-point and quantized predictions disagree on zero of the 960 held-out test windows.

Baseline threshold candidates came from training-window means. Selection used validation balanced accuracy, yielding **1.2373046875 A**. Each experiment contributes only two overlapping windows. Experiment-level predictions average the two windows' scores before classification. Windows are not independent experiments, and these results do not establish generalization to real vehicle windows.

See `report.json`, `manifest.json`, and `window_predictions.json` in the current model directory for full results, failure-case fields, and model/data/split hashes. The four fixed vectors exported by TI exactly match the PC raw integer outputs. Additional integration vectors cover both classes and scores near the decision boundary.

## NPU artifacts and hardware status

The current model's `deployment/` directory contains the cross-compiled `mod.a`, `tvmgen_default.h`, generated C sources, compilation log, and hash evidence. Convolution, pooling, and fully connected layers were offloaded to the NPU; reshape and padding remain on the CPU.

The compiler reports static library sections of **1,122 bytes of code**, **1,966 bytes of read-only data**, and **2,208 bytes of read/write data**, for **5,296 bytes total**. These are not the linked firmware size, measured board RAM/Flash use, or inference timing.

**The PC model and the compiled library have different input contracts.** The compiled library uses int8 inputs and outputs. The current v3 header requires the caller to convert each raw current sample as follows:

```text
input_int = clip(((int32_t)((raw_current_A - 1.3224177) * 150)) >> 5, -128, 127)
```

Use the parameters from the matching generated header and the target C integer-cast and shift semantics. Do not pass raw float current directly to the NPU interface or reuse parameters from an earlier version. The actual board conversion and output agreement still require fixed-vector validation.

`deployment_status.json` and `verification.json` record the evidence for stages A1–A7. Final firmware linking, flashing, board execution and timing, real normal/pinch datasets, closed-loop stop/release behavior, and mechanical delay remain unverified. See the [board integration notes](firmware/README.md) and [real-data contract](firmware/DATA_CONTRACT.md), currently in Chinese. The telemetry validator checks format only; the synthetic telemetry example is not board evidence.

## Validation and rebuilding

### Checks using the published model

After setting `TI_DEMO_PYTHON` as in the quick start, the following checks do not retrain the model:

```powershell
& $env:TI_DEMO_PYTHON -B -m unittest discover -s tests -v
& $env:TI_DEMO_PYTHON -B scripts/verify_delivery.py

# Validate the synthetic telemetry format only.
& $env:TI_DEMO_PYTHON -B firmware/validate_telemetry.py firmware/examples/telemetry.synthetic.jsonl
```

**The full unit-test suite still depends on external source files.** `tests/test_data.py` reads the original workbook and original split manifest at the paths recorded in `data/dataset_manifest.json`:

```text
C:\ece3906\ece3906test\MotorsData_rev.xlsx
C:\ece3906\ece3906test\artifacts\split_manifest.json
```

The dataset provenance test fails if these files are unavailable. Committing the derived `data/` directory does not remove this dependency. The PC demo itself does not read those external files. Making the full test suite portable remains separate work.

`scripts/verify_delivery.py` exercises the local HTTP service against the published golden vectors. It verifies that ordinary service startup and requests do not alter published artifacts, then **writes updated verification evidence, deployment status, and manifest hashes** into the current model directory. Run it when refreshing that evidence is intended. The telemetry command validates only the example's schema and never establishes board execution.

### Rebuild prerequisites

Rebuilding requires more than the PC demo environment:

- A Python 3.10 environment with the matching TI Tensorlab components, TI MCU NNC, PyTorch, and other training dependencies. `requirements.txt` lists service dependencies only; it does not install the TI training toolchain.
- The original workbook and fixed split manifest. `scripts/prepare_data.py` defaults to the sibling `ece3906test` paths above and accepts `--source` and `--split-source`. The build wrapper currently uses the defaults.
- A compatible C2000 compiler. The original run used the local `.tools/ti-cgt-c2000_25.11.1.LTS` extraction. The compiler installation and installer are not committed.

Full original tool versions are recorded in `logs/environment.json`. Compiler download and extraction provenance is in `logs/compiler_extraction.json`. The original compiler was unpacked without running its installer. `scripts/extract_compiler.py` expects the separately obtained installer and the `dade` reader under `.tools/`; those inputs must be restored before that script can be reused.

Once the prerequisites and paths are in place:

```powershell
# Select the full TI environment, rather than the minimal demo environment.
$env:TI_DEMO_PYTHON = 'C:\ece3906\.conda-ti310\python.exe'

# Create a new run and model version, train, quantize, compile, evaluate, and check.
.\build_ti_demo.ps1
```

The build creates a new local version and updates this project's `active_model.json`; previous local versions and failure logs are retained. Restart the demo afterward. A running service detects changes to the active pointer or bound artifacts and rejects stale reports. A nonzero build exit code indicates an incomplete stage; inspect `logs/<run>.status.json`, the matching `.log`, and the training/compilation logs in the run directory. Repackaging an old run with `scripts/package_deployment.py` also requires its local `runs/` files and source status, which are not all included in this repository.

The project applies its TI adaptations within its own process without modifying shared TI packages: Windows data links become local directory copies; the three fixed split lists are enforced; QAT validation disables observers and checks that their buffers remain unchanged; export captures the actual output quantization scale. The final `validation_observer_isolation.json` records 20 validation passes without calibration-statistic updates.

| Entry point | Purpose |
|---|---|
| `scripts/prepare_data.py` | Derive data from the original workbook and fixed split |
| `scripts/verify_data_loader.py` | Compare exported windows with the installed TI loader |
| `scripts/run_ti.py` | Run the TI training, quantization, and compilation pipeline |
| `scripts/evaluate.py` | Evaluate and package a model |
| `scripts/package_deployment.py` | Bind compilation evidence from an existing local run |
| `model_runtime/` | Shared inference and data-import logic |
| `serve.py` | Local HTTP service |

## Sources and limitations

Dos Reis, Wallace; Couto, Giselle; Morandin Junior, Orides (2021), *Permanent Magnet Direct Current Worm Geared Motor Data: Voltage, Current, and Speed*, Mendeley Data V2, DOI `10.17632/2rkpsss6fd.2`. [Dataset source](https://data.mendeley.com/datasets/2rkpsss6fd/2).

The project retains the CC BY 4.0 attribution recorded for the source data. The dataset authors do not endorse this model's conclusions. Original workbook SHA-256:

```text
85203c4b3ad6fbdd05221e1be7fd41ce733376c0f316d7fd5542b604a6854605
```

This project's window processing does not use future samples. The causality of the data publisher's original filtering has not been verified. A 128-sample window represents **1.28 seconds of history**, not an anti-pinch response time.

Official integration references: [TI quantization](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/features/quantization.html) and [F28P55 fixed-vector deployment](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/deployment/npu_device_deployment.html#ccs-studio-walkthrough-f28p55x).
