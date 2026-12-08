# 音频生成与封存

GCM-Bench 的初始提问和打断语使用 `qwen-audio-3.0-tts-plus` 合成，覆盖四种用户音色。每个 WAV 使用 16 kHz 单声道 PCM16，将初始提问、预设的静默延迟、打断语和尾部静默按时间顺序拼接。打断起止秒数与 WAV 一起封存。

| 标识 | 用户音色 ID |
| --- | --- |
| A | `longanlingxin` |
| B | `qwen-audio-3.0-tts-plus-longlangmoyue` |
| C | `qwen-audio-3.0-tts-plus-longyuyaoluan` |
| D | `qwen-audio-3.0-tts-plus-longyingqinglin` |

实验直接读取 `raa/` 中封存的 432 个 WAV。`samples.json` 中的 SHA-256 可用于检查字节级一致性。

`prompts/` 保存本次实验使用的提示语音频，格式为 16 kHz 单声道 PCM16LE。GCM-Bench 的 P1、P2 和 P3 使用 `qwen3-tts-flash` 的 `Cherry` 音色；FDB v1 使用独立的直接提问提示语。
