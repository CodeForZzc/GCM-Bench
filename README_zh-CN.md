# RAA 数据集与评测

[English](README.md) | [简体中文](README_zh-CN.md)

RAA（Referent Anchoring Accuracy，指代锚定准确率）用于评测全双工语音模型在列举式回答被用户打断后，能否将后续响应锚定到用户实际听到的内容项。

本仓库提供：

- 108 条合成语音评测输入及打断元数据；
- Baseline 推理与 P1 已播放音频上下文注入实现；
- ASR 转录、RAA Judge 与离线数据完整性校验工具；
- 数据集构建脚本和复现说明。

## 仓库结构

```text
raa_bench/
  data/                         # 108 条 RAA 样本及元数据
  scripts/                      # 最小推理与评测链路
  .env.example                  # 外部服务配置模板
  requirements.txt
```

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r raa_bench/requirements.txt
cp raa_bench/.env.example raa_bench/.env
```

先运行无需网络和 API 密钥的数据校验：

```bash
python raa_bench/scripts/validate_open_source_data.py
```

完整的端到端运行方法见 [raa_bench/README.md](raa_bench/README.md)，数据格式见 [raa_bench/data/README.md](raa_bench/data/README.md)。

## 数据集规模

数据集包含 108 条样本，由 12 个选定场景、3 个打断延迟（12、16 和 20 秒）与 3 类打断意图（`elaborate`、`next` 和 `confirm`）组合而成。每条样本包含一个 16 kHz 单声道 `input.wav` 文件和一个 `interrupt.json` 元数据文件。

## 外部服务

端到端推理、TTS、ASR 和 Judge 流水线默认使用 DashScope/Qwen 服务。使用者需要自行申请 API 密钥、承担调用成本，并遵守相应的服务条款。离线数据校验不会调用任何外部服务。

## 许可证

代码和数据采用 [Apache License 2.0](LICENSE)。版权所有 © 2026 Taobao。
