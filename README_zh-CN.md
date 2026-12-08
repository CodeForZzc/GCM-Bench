# GCM-Bench

[English](README.md) · [PACE 预印本](https://arxiv.org/abs/2608.07631)

GCM-Bench 用于评测全双工语音对话中的 Generative Context Mis-anchoring（GCM）。它检验语音助手在列举式回答被打断后，能否根据播放边界处的条目，**展开当前项、转到下一项或只复述当前项**。实验比较 PACE（Playback-Aligned Context Engine）与仅取消当前回答的基线。

两组各评测相同的 432 条输入。PACE 使用 P1 和 5 秒回放窗口，指代锚定准确率（RAA）从 **22.9%（99/432）**提高到 **86.8%（375/432）**，配对增益为 **63.9 个百分点**（按场景重采样的 95% CI [55.3, 73.4]）。

## 数据集

GCM-Bench 包含 **432 条实验输入**，覆盖 12 个列举场景、3 个打断延迟（初始提问结束后 12、16、20 秒）、3 类操作和 4 种合成用户音色。每类操作 144 条。每条输入包含 16 kHz 单声道 `input.wav`，以及记录打断起止时刻和操作类型的 `interrupt.json`。其中 `interrupt_type` 用 `confirm` 表示复述操作（`repeat`）。

## 复现

克隆仓库后，可以离线校验全部 432 条输入并重算本文结果。

```bash
git clone https://github.com/CodeForZzc/GCM-Bench.git
cd GCM-Bench
python3 raa_bench/scripts/validate_open_source_data.py
python3 raa_bench/scripts/reproduce_results.py
```

连接模型服务重跑实验时，先按[评测指南](raa_bench/README.md)配置服务密钥和转写用的 OSS 临时目录。用一对样本确认推理、转写和评分后，再运行两组各 432 条输入的主实验。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r raa_bench/requirements.txt
cp raa_bench/.env.example raa_bench/.env
# 填写 raa_bench/.env 后执行
python raa_bench/scripts/run_gcm.py --sample raa_A_003
python raa_bench/scripts/run_gcm.py --panel main
```

消融和 FDB v1 的完整命令、外部数据获取方式及输出格式见[评测指南](raa_bench/README.md)。在线结果可能随模型服务状态和生成波动变化。

## 实验配置

| 环节 | 配置 |
| --- | --- |
| 用户音频合成 | `qwen-audio-3.0-tts-plus`，音色为 `longanlingxin`、`qwen-audio-3.0-tts-plus-longlangmoyue`、`qwen-audio-3.0-tts-plus-longyuyaoluan`、`qwen-audio-3.0-tts-plus-longyingqinglin` |
| 助手回复 | 主实验、消融和组件对照均使用 `qwen3.5-omni-flash-realtime`，音色 `Ethan` |
| P1 语音分隔指令 | 使用 `qwen3-tts-flash` 和 `Cherry` 音色合成。[指令原文](raa_bench/scripts/dashscope_common.py#L49-L51) |
| 语音转写 | `qwen3-asr-flash-filetrans`，保留词级时间戳 |
| 自动评分 | `gpt-6.2-sol`，分别判断指代对象和请求操作是否正确 |

两组在标注的打断起点取消当前回答。PACE 根据时间对齐的录音估计已播放的音频前缀，并按以下顺序将音频输入模型。

```text
已播放音频前缀的末尾最多 5 秒（估计）→ P1 语音分隔指令 → 用户打断语音
```

## 主实验结果

**RAA** 是有效回复中指代对象和操作均正确的比例。**TOR**（turn-obedience rate，有效回复率）是全部输入中得到有效回复的比例。回复的词级时间戳跨度达到 1 秒或转写文本超过 3 词，即计为有效回复。两组均有 **432/432 条有效回复**。

| 请求操作 | 仅取消 | PACE（P1 + 5 秒） |
| --- | ---: | ---: |
| 展开当前项 | 3/144（2.1%） | 123/144（85.4%） |
| 转到下一项 | 90/144（62.5%） | 135/144（93.8%） |
| 只复述当前项 | 6/144（4.2%） | 117/144（81.3%） |
| **总体 RAA** | **99/432（22.9%）** | **375/432（86.8%）** |

### 消融实验

每个条件含 144 个输入，三类操作各 48 个。

| 对照 | 各条件的 RAA |
| --- | --- |
| 固定 P1，调整回放窗口 | 2.5 秒 **120/144** · 5 秒 **127/144** · 10 秒 **104/144** |
| 固定 5 秒回放窗口，调整语音分隔指令 | P1 **119/144** · P2 **115/144** · P3 **118/144** |
| 回放音频与语音分隔指令 | 最近 5 秒 + P1 **133/144** · 仅最近 5 秒音频 **129/144** · 打断前第 5–10 秒音频 + P1 **51/144** |

固定 P1 和音频长度后，回放最近 5 秒的 RAA 比回放打断前第 5–10 秒高 **56.9 个百分点**（配对 95% CI [48.6, 65.3]）。

### 人工评估

人评覆盖 48 对输入，三类操作各 16 对。四位评审员各自标注同一批 96 条录音，实验条件对评审员隐藏。下表采用四人的最终提交和同批录音的自动评分。

| 评分来源 | 仅取消 | PACE（P1 + 5 秒） | 与自动评分一致 |
| --- | ---: | ---: | ---: |
| GPT-6.2-Sol | 11/48（22.9%） | 43/48（89.6%） | — |
| R1 | 12/48（25.0%） | 45/48（93.8%） | 89/96（92.7%） |
| R2 | 13/48（27.1%） | 45/48（93.8%） | 88/96（91.7%） |
| R3 | 12/48（25.0%） | 44/48（91.7%） | 90/96（93.8%） |
| R4 | 11/48（22.9%） | 45/48（93.8%） | 86/96（89.6%） |

四位评审员在 **86/96 条（89.6%）**上全票一致，Fleiss’ κ 为 **0.874**。91 条至少获得三人同票，其中 **86/91（94.5%）**与自动评分一致，另有 5 条平票。在两组均获得多数结论的 43 对中，PACE 成功 **41/43（95.3%）**，仅取消组成功 **10/43（23.3%）**，配对增益为 **72.1 个百分点**。

## Full-Duplex-Bench v1（User Interruption）

仅取消和 PACE 各评测相同的 200 条官方用户打断输入。两组均使用 `qwen3.5-omni-flash-realtime` 和 `Ethan` 音色，由 `qwen3-asr-flash-filetrans` 转写，`gpt-6.2-sol` 评估回复质量。 [评测基准](https://arxiv.org/abs/2503.04721)

两组在标注的打断起点停止当前回答，等待用户语音和标注的打断区间都结束。随后，仅取消组提交用户问题，PACE 依次提交最近已播放的助手音频（最多 5 秒）、语音分隔指令和用户问题。FDB v1 使用的分隔指令为 *“That was your earlier reply, before I interrupted. Please answer my next question directly:”*。

| 指标 | 仅取消 | PACE |
| --- | ---: | ---: |
| 有效回复率（TOR） | 200/200（100.0%） | 200/200（100.0%） |
| 回复质量均值（0–5 分） | 4.655（n = 200） | 4.655（n = 200） |
| 首词时延均值（ms） | 856.6（n = 200） | 940.0（n = 200） |
| 首词时延 P90（ms） | 940（n = 200） | 1,060（n = 200） |

首词时延从 FDB 标注的打断结束点算到助手新回复的首词。按 200 个 Case 配对计算，PACE 相较于仅取消的回复质量均值差为 **0.000 分**（95% CI [−0.065, +0.065]），首词时延平均增加 **83.4 ms**（95% CI [63.1, 103.6]）。置信区间按 Case 重采样。

## 引用与许可证

使用已公开的数据或代码时，请参考[引用信息](CITATION.cff)。已公开的数据和代码采用 [Apache License 2.0](LICENSE)。
