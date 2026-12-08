# GCM-Bench 数据

每条输入由初始用户请求、打断延迟、用户打断语音和留给助手回复的尾部静音组成。本文实验使用 12 个列举场景、3 个打断延迟、3 类打断操作与 4 种合成用户音色，共 432 条输入。

```text
data/
  scenarios.json
  samples.json
  prompts/
  raa/
    raa_A_001/
      input.wav
      interrupt.json
```

`samples.json` 记录统一样本 ID、样本组合与音频 SHA-256。样本 ID 可用作推理和评分脚本的样本选择参数，其中 `A` 到 `D` 表示四种用户音色。

每个输入为 16 kHz 单声道 PCM16 WAV。`interrupt.json` 是含一条记录的数组，主要字段如下。

| 字段 | 含义 |
| --- | --- |
| `context`、`interrupt` | 初始请求与打断语的文本 |
| `timestamp` | 打断语在输入 WAV 时间轴上的起止秒数 |
| `interrupt_type` | `elaborate`、`next` 或 `confirm`。其中 `confirm` 对应论文中的 `repeat`（只复述当前项） |
| `delay_seconds` | 初始请求结束到打断语开始之间的预设延迟 |
| `sample_id`、`base_sample_id` | 完整样本 ID 与跨音色共享的基础样本 ID |
| `scenario_id`、`voice_label` | 场景 ID 与音色标识 |
| `user_audio_model`、`user_audio_voice` | 用户语音合成服务的模型与音色 ID |

从仓库根目录运行 `python3 raa_bench/scripts/validate_open_source_data.py` 可以逐条核对 WAV 与清单。
