# F28P55 板端接入与遥测

这里交付的是协议、格式验证器和实际开发板接入步骤。`examples/telemetry.synthetic.jsonl` 的数值是**人工编写的格式示例**，没有来自开发板的推理、耗时或控制动作。本次正式模型 `motor_load_cls1k_int8_trainonly_v1` 来自 `formal_raw128_v3`，已有实际 F28P55 NPU 目标库与头文件；编译结果以当前模型的 `artifacts/<model_id>/deployment_status.json`、对应 run 日志和文件哈希为准。固件完整链接、烧录、板端执行及机械动作仍未验证。

## 本次生成库的实际输入输出

已核对 `runs/motor_load_ti_v1/run/formal_raw128_v3/compilation/artifacts/tvmgen_default.h` 和同目录上层的 `compile_evidence.json`、`run.log`：TI MCU NNC 2.1.2 使用 C2000 编译器 25.11.1，目标为 `c, ti-npu type=hard skip_normalize=true output_int=true`。头文件定义 `TVMGEN_DEFAULT_TI_NPU`，输入 `int8[1,1,128,1]`，输出 `int8[1,2]`。这与电脑 ONNX 接收的原始电流 `float32[1,1,128,1]` 是两个调用契约。

`skip_normalize=true` 要求调用方在送入目标库前逐点执行头文件给出的转换：

```text
input_int = clip(((int32_t)((input_float + bias) * scale)) >> shift, -128, 127)
bias = -1.3224177
scale = 150.0
shift = 5
```

`input_float` 对应以 A 为单位的原始电流。顺序必须是浮点加偏置/乘比例、转 `int32_t`、右移，再饱和到 int8；不能直接把 raw float 缓冲区传入目标接口，也不能将转换改成四舍五入或将右移替换为浮点除法。负数转换/右移行为以目标 C2000 编译器及实际固定向量检查为准。转换前检查非有限值和有效量程，避免 int32 中间值溢出。具体实现应读取本次生成的 `tvmgen_default_bias_data`、`tvmgen_default_scale_data` 和 `tvmgen_default_shift_data`；重训后重新生成并核对，不沿用这组常数。

本次头文件真实声明 `TI_NPU_init()`、`tvmgen_default_run(struct tvmgen_default_inputs*, struct tvmgen_default_outputs*)`，以及 `tvmgen_default_finished` 完成标志。输入结构成员为 `onnx__Add_0`，输出结构成员为 `output`；两者的 `void*` 分别指向上述 int8 输入/输出缓冲区。初始化、完成等待、对齐和内存段配置应沿用匹配的 SDK 固定向量工程，并在开发板验证。本文没有用示意 API 代替真实头文件。

量化电脑输出目前以 float32 传输整数值，目标库输出为 int8。当前导出的输出解码为 `logit = raw_output * 0.0625`，类别顺序 `loaded,no_load`；该数值来自本次 `output_decode.json`，后续必须随模型版本更新。实际板端 raw 输出和解码结果都应与同版 golden vectors 比较，不能只比较类别。

编译日志的 **mod.a 静态库统计**如下：Code 1,122 bytes；RO Data 1,966 bytes；RW Data 2,208 bytes；合计 5,296 bytes。它们不是完整固件的 Flash/RAM 占用，不包括尚未集成并链接的采集、通信、控制和系统开销，也不是开发板测量值。运行耗时与机械响应仍无实测。

当前核对的 `mod.a` SHA-256 为 `b1b93de78d5bdf7898b800d026b0fa240c860cb6c8692e323f23c38502a0cdb4`，头文件为 `58e94abc80fc8adf1e4fb25b439d10d1ba5d08b27149a4abb9d57b0e44e49e74`，编译来源量化 ONNX 为 `1115462c207d99d5b3c108b4141a4978cf7e018db9f9a256ad7fe44aabb54918`。之后以当前模型 manifest 的绑定哈希为准。旧 v2 的输入偏置和右移不同，不能混用其头文件或转换参数。

## 接入实际 TI 固定向量工程

先确认实际芯片、LaunchPad 型号、C2000Ware、CCS、C2000 编译器及调试连接。所有新工程、缓存和日志继续放在 `C:/ece3906/3906test by TI/firmware/` 内；原工程与环境仅作为只读依赖。

TI 的 F28P55 教程给出了可核对的路径：在 CCS Resource Explorer 按 `LAUNCHXL-F28P55X` 筛选并导入 `arc_fault_dataset_validation_f28p55x`。教程列出 C2000Ware 6.00 和 CCS 20.2.0 或更新版本；实际安装版本和开发板兼容性仍须记录。该例只是固定向量验证入口，不能沿用它的电弧类别语义。[官方 F28P55 CCS 教程](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/deployment/npu_device_deployment.html#ccs-studio-walkthrough-f28p55x)

只使用同一次电机模型 run 实际生成并核对哈希的四个文件：

| 本次 ModelMaker 源文件 | 导入的例程内目标位置 |
| --- | --- |
| `compilation/artifacts/mod.a` | `artifacts/mod.a` |
| `compilation/artifacts/tvmgen_default.h` | `artifacts/tvmgen_default.h` |
| `training/quantization/golden_vectors/test_vector.c` | `test_vector.c` |
| `training/quantization/golden_vectors/user_input_config.h` | `user_input_config.h` |

这四个位置来自[官方文件清单](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/deployment/npu_device_deployment.html#required-files-from-modelmaker)。以实际生成文件为准；缺文件时保留失败/阻塞状态，不制作占位库。使用生成头文件和所导入 SDK 示例的真实接口，不从网页伪代码推测函数名。

配置实际 LaunchPad 目标，编译并检查链接结果。烧录后，在 `application_main.c` 推理调用后的断点查看 `test_result`；教程定义 `1` 为固定向量检查通过、`0` 为失败。[官方调试步骤](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/deployment/npu_device_deployment.html#step-5-debug-and-verify)

每次实际验证保存：模型与目标库 SHA-256、板号与芯片、SDK/编译器/固件版本、编译日志、向量 ID、原始输出、解码方式、容差及其依据。先比较相同量化模型的 PC 与板端结果；整数、反量化 logits 和分类分别列出。随后单独测量预处理时间、NPU 时间、RAM/Flash 和端到端机械响应。网络请求耗时和窗口历史长度不替代这些测量。

## 遥测协议 1.0

串口/USB 桥接器后续可逐行输出 UTF-8 JSON（JSONL），每行一条 `inference` 消息。`telemetry.schema.json` 描述字段类型；`validate_telemetry.py` 同时校验跨字段约束、时间顺序和可选模型绑定。此处没有串口驱动，也不会发送电机控制指令。

| 字段 | 含义 |
| --- | --- |
| `protocol_version`, `source`, `execution_location` | `1.0`；真实板声明 `board` / `F28P55 NPU`；示例声明 `synthetic_format_example` / `synthetic` |
| `task_id`, `model_id`, `model_sha256`, `preprocessing_version` | 任务与部署模型身份；模型哈希绑定 manifest 中量化 ONNX 的哈希 |
| `session_id`, `run_id`, `board_id`, `firmware_version` | 运行、板号、固件与采集会话 |
| `sequence`, `clock_id`, `device_time_us` | 同会话序号及设备单调微秒时钟；复位/回绕须更换会话或时钟 ID |
| `window` | 包含首末样本的索引、实际声明的标称采样率、输入信号列表 |
| `quality` | 有效性、实收样本数、丢样、饱和、时间错误和驱动故障 |
| `input_sha256` | PC 参考输入张量（当前为原始电流），按 NCHW 顺序、little-endian float32 连续字节计算；这是目标库输入转换之前的向量身份，不是 int8 缓冲区哈希 |
| `raw_output` | 真实接口返回的数值、dtype 和 `decode_id`；不能把整数直接当概率 |
| `predicted_class` | manifest 类别索引与名称，必须配对 |
| `control_state`, `faults` | 实际控制状态与故障码；本公开负载任务不自动触发保护 |
| `event_timestamps_us`, `timings_us` | 可选事件时刻、预处理及 NPU 耗时；未测量用 `null` 或不提供 |

`decode_id` 用 `sha256:` 加 manifest 的 `output_decode` 规范 JSON 哈希（排序键、分隔符 `,` 与 `:`、UTF-8）；工具的 `decode_contract_id()` 给出唯一实现。量化输出具体 dtype/scale/zero point 必须来自本次模型与目标接口。协议验证只校验声明和格式，数值一致性仍需独立固定向量比较。

有效公开负载输入要求完整 128 点、100 Hz、`current_A` 单通道；类别为 `loaded=0`、`no_load=1`。电压可以显示，未进入当前网络。输入无效时 `raw_output`、`predicted_class` 必须同时为 `null`，不能默认判空载。设备数据中的故障必须保留。

事件时刻包括 `t_contact`、`t_model_trigger`、`t_stop_command`、`t_reverse_command`、`t_mechanical_stop` 和 `t_mechanical_reverse`，统一到同一经核对的设备时基。接触真值必须有独立来源说明；不强制接触先于模型触发，因为实际报告需要保留误触发。公开负载数据不允许填造接触真值。PC 串口到达时间可单独存入接收日志，不能替换设备时钟。

在项目根目录运行格式验证：

```powershell
& 'C:/ece3906/.conda-ti310/python.exe' -B firmware/validate_telemetry.py firmware/examples/telemetry.synthetic.jsonl
& 'C:/ece3906/.conda-ti310/python.exe' -B -m unittest discover -s tests -p test_telemetry.py -v
```

真实遥测日志可附加 `--manifest artifacts/<model_id>/manifest.json`，验证模型版本、量化模型哈希、预处理、输入和输出解码身份。示例故意使用虚构身份，不能通过真实模型绑定。即使声明 `source=board`，验证器也始终返回 `format_only=true`、`board_execution_verified=false`；仅凭 JSON 字段不能启用网页板端后端或宣布板端通过。

实际保护链应在 MCU 内完成采样、环形缓冲、因果预处理、NPU、输出解码与经硬件团队确认的停止/释放逻辑；遥测异步上传。当前不规定未验证的阈值、防抖时间、力限值或反转 API。
