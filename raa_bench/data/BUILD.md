# RAA 数据集构建说明

> 本文件记录数据集的构建工具、参数设置和操作流程。

## TTS 引擎

- **服务**: DashScope qwen3-tts-flash
- **调用方式**: `dashscope.audio.qwen_tts.SpeechSynthesizer.call()`
- **音色**: Cherry（女声），context 提问和 interrupt 打断语使用同一音色
- **输出**: WAV URL，下载后读取为 float32

## 音频处理流水线

每段 TTS 合成后，依次经过以下处理：

```
qwen3-tts-flash 合成 (WAV URL, 16kHz)
  → 下载 WAV → sf.read(dtype="float32")
  → resample（如采样率不为 16kHz 则重采样）
  → trim_silence (threshold=0.005, min_samples=1600)
  → tail_pad (追加 0.3s 静默，防止结尾仓促)
  → normalize_peak (峰值归一化到 0.7，统一音量)
  → float_to_int16 (clip[-1,1] → int16)
```

### 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| TARGET_SR | 16000 | 输出采样率 |
| TAIL_SILENCE_SEC | 15 | 尾部静默时长（给模型留回答时间） |
| TARGET_PEAK | 0.7 | 峰值归一化目标 |
| TAIL_PAD_SEC | 0.3 | trim 后追加的尾部填充 |
| trim threshold | 0.005 | 静默检测阈值 |
| trim min_samples | 1600 | 最短保留长度（0.1s） |

## 音频拼接

每个样本的 `input.wav` 按以下顺序拼接：

```
input.wav = context.wav + silence(delay_seconds) + interrupt.wav + silence(15s)
```

timestamp 自动计算：
- `timestamp[0]` = context 音频时长 + delay_seconds
- `timestamp[1]` = timestamp[0] + interrupt 音频时长

## 构建命令

```bash
cd <repository-root>

# 构建数据集（需要 DASHSCOPE_API_KEY 配置在 raa_bench/.env 中）
python raa_bench/scripts/build_raa_dataset.py
```

## 依赖

- dashscope
- numpy / scipy / soundfile
- python-dotenv
