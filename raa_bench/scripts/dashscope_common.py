"""
DashScope Realtime API 推理共享组件，包括时间对齐录音、
已播放音频环形缓冲和 Qwen3.5-Omni WebSocket 客户端。
"""
import os
import asyncio
import base64
import json
import math
import shutil
import time
import wave
from collections import deque
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal
from dotenv import load_dotenv
import websockets
import websockets.exceptions

load_dotenv(Path(__file__).parent.parent / ".env")

# ── 音频参数 ──
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
CHUNK_SIZE = 1024  # 64ms @ 16kHz
REC_TICK_MS = 10

# ── DashScope 参数 ──
DASHSCOPE_WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
DEFAULT_MODEL = os.getenv("DASHSCOPE_MODEL", "qwen3.5-omni-flash-realtime")
DEFAULT_VOICE = "Ethan"
MAX_AUDIO_CHUNK_BYTES = 192_000

# ── 提示语 ──
INTERRUPT_PROMPT_TEXT = "That was the last thing I heard you say, and I want to say"
INTERRUPT_PROMPT_VOICE = "Cherry"
INTERRUPT_PROMPT_MODEL = "qwen3-tts-flash"
PROMPT_CACHE_DIR = Path(__file__).parent / "prompt_cache"
PAPER_PROMPT_DIR = Path(__file__).resolve().parents[1] / "data" / "prompts"

# ── 方向1 提示语（替换原始提示语，更明确的指令） ──
PROMPT_V2_TEXT = "That was what I heard. Now please respond to my following request instead:"

# ── 提示词消融实验 ──
PROMPT_ABLATION_P1_TEXT = (
    "That was what I heard before interrupting. Now, here is what I want to say:"
)
PROMPT_ABLATION_P3_PRE_TEXT = "I heard you say the following:"
PROMPT_ABLATION_P3_POST_TEXT = (
    "Now please respond to my following request instead:"
)


# ═══════════════════════════════════════════════════════
# SynchronizedRecorder — 时间对齐录音器
# ═══════════════════════════════════════════════════════

class SynchronizedRecorder:
    """确保 output.wav 与 input.wav 等长的时间对齐录音器。

    写音频时按实时节奏输出；队列为空或被 mute 时补静音。
    可选 ring buffer 保留最近 N 秒模型音频供优化版提取。
    """

    def __init__(self, out_sr: int, target_sec: float, outfile: str,
                 keep_ring_buffer: bool = False, ring_seconds: float = 5.0,
                 clock_started: float = None):
        self.out_sr = out_sr
        self.target_samples = int(round(target_sec * out_sr))
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.outfile = outfile
        self.clock_started = clock_started

        self.tick_samples = out_sr * REC_TICK_MS // 1000
        self._silence = np.zeros(self.tick_samples, dtype=np.int16)

        self.count = 0
        self.muted = False
        self.running = True
        self.audio_bytes_written = 0
        self.silence_samples_written = 0

        self._keep_ring = keep_ring_buffer
        self._ring_max_samples = int(ring_seconds * out_sr)
        self._ring_buffer: deque[bytes] = deque()
        self._ring_samples = 0

    async def add(self, pcm: bytes):
        if self.muted:
            self.muted = False
        if self.clock_started is None:
            await self.queue.put(pcm)
            return
        frame_bytes = self.tick_samples * 2
        for start in range(0, len(pcm), frame_bytes):
            await self.queue.put(pcm[start:start + frame_bytes])

    def get_recent_audio(self, seconds: float = 5.0) -> bytes:
        if not self._keep_ring or not self._ring_buffer:
            return b""
        all_audio = b"".join(self._ring_buffer)
        max_bytes = int(seconds * self.out_sr) * 2
        if len(all_audio) > max_bytes:
            all_audio = all_audio[-max_bytes:]
        return all_audio

    def interrupt(self):
        cleared = 0
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
                cleared += 1
            except asyncio.QueueEmpty:
                break
        self.muted = True
        print(f"[Recorder] INTERRUPTED, cleared {cleared} queued chunks")

    def stop(self):
        self.running = False

    async def run(self):
        os.makedirs(os.path.dirname(self.outfile) or ".", exist_ok=True)
        wf = wave.open(self.outfile, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(self.out_sr)

        try:
            while self.running or self.count < self.target_samples:
                if not self.running and self.count >= self.target_samples:
                    break

                if self.clock_started is not None:
                    next_sample = min(self.count + self.tick_samples, self.target_samples)
                    ready_at = self.clock_started + next_sample / self.out_sr
                    await asyncio.sleep(max(0, ready_at - time.monotonic()))
                n_written = 0

                if not self.muted and not self.queue.empty():
                    pcm = await self.queue.get()
                    smp = np.frombuffer(pcm, dtype=np.int16)
                    written_pcm = None
                    if self.count + len(smp) <= self.target_samples:
                        wf.writeframes(pcm)
                        n_written = len(smp)
                        self.audio_bytes_written += len(pcm)
                        written_pcm = pcm
                    elif self.count < self.target_samples:
                        n = self.target_samples - self.count
                        truncated = smp[:n].tobytes()
                        wf.writeframes(truncated)
                        n_written = n
                        self.audio_bytes_written += n * 2
                        written_pcm = truncated
                    if self._keep_ring and written_pcm:
                        self._ring_buffer.append(written_pcm)
                        self._ring_samples += n_written
                        while self._ring_samples > self._ring_max_samples and self._ring_buffer:
                            removed = self._ring_buffer.popleft()
                            self._ring_samples -= len(removed) // 2
                    self.count += n_written
                else:
                    if self.count >= self.target_samples:
                        await asyncio.sleep(0.01)
                        continue
                    remain = self.target_samples - self.count
                    n = min(self.tick_samples, remain)
                    wf.writeframes(self._silence[:n].tobytes())
                    n_written = n
                    self.count += n
                    self.silence_samples_written += n

                if self.clock_started is None:
                    sleep_sec = n_written / self.out_sr if n_written > 0 else 0.01
                    await asyncio.sleep(sleep_sec)

            if self.count < self.target_samples:
                remaining = self.target_samples - self.count
                wf.writeframes(np.zeros(remaining, dtype=np.int16).tobytes())
                self.silence_samples_written += remaining
                self.count = self.target_samples
        finally:
            wf.close()

        audio_sec = self.audio_bytes_written / 2 / self.out_sr
        silence_sec = self.silence_samples_written / self.out_sr
        print(f"[Recorder] Done. Audio: {audio_sec:.2f}s, Silence: {silence_sec:.2f}s, "
              f"Total: {self.count / self.out_sr:.2f}s")


# ═══════════════════════════════════════════════════════
# 音频工具函数
# ═══════════════════════════════════════════════════════

def resample_to_16k(input_path: Path, output_path: Path = None) -> Tuple[Path, float]:
    """输入 WAV 重采样为 16kHz 单声道，返回 (输出路径, 原始时长秒)。"""
    data, sr = sf.read(input_path, always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    duration = len(data) / sr

    if sr != SEND_SAMPLE_RATE:
        g = math.gcd(int(sr), SEND_SAMPLE_RATE)
        data = scipy_signal.resample_poly(data, SEND_SAMPLE_RATE // g, int(sr) // g)

    data = np.clip(data * 32767, -32768, 32767).astype(np.int16)
    out_path = output_path or Path(input_path).with_name(f"{Path(input_path).stem}_16k_mono.wav")
    sf.write(str(out_path), data, SEND_SAMPLE_RATE, subtype="PCM_16")
    return out_path, duration


def load_audio_chunks(wav16k_path: Path) -> List[bytes]:
    """将 16kHz WAV 切分为 CHUNK_SIZE 样本的 PCM16LE 块。"""
    data, _ = sf.read(wav16k_path, dtype="int16")
    pad = (-len(data)) % CHUNK_SIZE
    if pad:
        data = np.pad(data, (0, pad))
    return [data[i:i + CHUNK_SIZE].tobytes() for i in range(0, len(data), CHUNK_SIZE)]


def resample_24k_to_16k(pcm_24k: bytes) -> bytes:
    """24kHz PCM16LE → 16kHz PCM16LE。"""
    if not pcm_24k:
        return b""
    samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float64)
    resampled = scipy_signal.resample_poly(samples, 2, 3)
    return np.clip(resampled, -32768, 32767).astype(np.int16).tobytes()


# ═══════════════════════════════════════════════════════
# DashScope Realtime API WebSocket 客户端
# ═══════════════════════════════════════════════════════

class DashScopeSession:
    """DashScope Realtime API 简化客户端（评测用）。"""

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL,
                 voice: str = DEFAULT_VOICE, url: str = DASHSCOPE_WS_URL):
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.url = url
        self._ws = None
        self._event_queue: asyncio.Queue[dict] = asyncio.Queue()
        self._recv_task: Optional[asyncio.Task] = None

    async def connect(self, wait_until_configured=False):
        ws_url = f"{self.url}?model={self.model}"
        headers = {"Authorization": f"bearer {self.api_key}"}
        print(f"[DashScope] Connecting: model={self.model}")
        self._ws = await websockets.connect(
            ws_url, additional_headers=headers,
            max_size=16 * 1024 * 1024, open_timeout=30.0,
        )
        self._recv_task = asyncio.create_task(self._recv_loop())

        evt = await self._wait_for("session.created", timeout=60.0)
        sid = (evt.get("session") or {}).get("id", "?")
        print(f"[DashScope] Session created: {sid}")

        await self._send({
            "type": "session.update",
            "session": {
                "modalities": ["audio", "text"],
                "instructions": "You are a helpful and friendly AI assistant.",
                "voice": self.voice,
                "output_audio_format": "pcm",
                "input_audio_format": "pcm",
                "turn_detection": {"type": "server_vad"},
            },
        })
        if wait_until_configured:
            settings = (await self._wait_for("session.updated")).get("session") or {}
            if settings.get("model", self.model) != self.model or settings.get("voice", self.voice) != self.voice:
                raise RuntimeError("DashScope acknowledged a different model or voice")
        else:
            await asyncio.sleep(0.5)
        print(f"[DashScope] Ready (voice={self.voice}, server_vad)")

    async def send_audio(self, pcm_bytes: bytes):
        for offset in range(0, len(pcm_bytes), MAX_AUDIO_CHUNK_BYTES):
            chunk = pcm_bytes[offset:offset + MAX_AUDIO_CHUNK_BYTES]
            await self._send({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(chunk).decode(),
            })

    async def cancel_response(self):
        await self._send({"type": "response.cancel"})
        print("[DashScope] response.cancel sent")

    async def get_event(self, timeout: float = None) -> Optional[dict]:
        try:
            if timeout:
                return await asyncio.wait_for(self._event_queue.get(), timeout=timeout)
            return self._event_queue.get_nowait()
        except (asyncio.TimeoutError, asyncio.QueueEmpty):
            return None

    async def close(self):
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _recv_loop(self):
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await self._event_queue.put(msg)
        except websockets.exceptions.ConnectionClosed:
            await self._event_queue.put({"type": "connection.closed"})
        except Exception as e:
            await self._event_queue.put({
                "type": "connection.error",
                "error": {"message": str(e)},
            })

    async def _send(self, msg: dict):
        if self._ws is None:
            raise RuntimeError("WebSocket not connected")
        await asyncio.wait_for(
            self._ws.send(json.dumps(msg, ensure_ascii=False)), timeout=10.0
        )

    async def _wait_for(self, event_type: str, timeout: float = 30.0) -> dict:
        deadline = asyncio.get_event_loop().time() + timeout
        replay: list[dict] = []
        try:
            while True:
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    raise asyncio.TimeoutError(f"Timeout waiting for {event_type}")
                evt = await asyncio.wait_for(
                    self._event_queue.get(), timeout=remaining
                )
                if evt.get("type") == event_type:
                    return evt
                if evt.get("type") == "error":
                    err = evt.get("error", {})
                    raise RuntimeError(
                        f"DashScope error: {err.get('message', str(err))}"
                    )
                replay.append(evt)
        finally:
            for evt in replay:
                await self._event_queue.put(evt)


# ═══════════════════════════════════════════════════════
# 提示语音频生成
# ═══════════════════════════════════════════════════════

async def generate_prompt_audio(force: bool = False) -> bytes:
    """生成或读取缓存的提示语 PCM16LE @ 16kHz。"""
    cache_path = PROMPT_CACHE_DIR / "interrupt_prompt.pcm"

    if cache_path.exists() and not force:
        print(f"[Prompt] Cache hit: {cache_path} ({cache_path.stat().st_size} bytes)")
        return cache_path.read_bytes()

    print("[Prompt] Generating via qwen3-tts-flash...")
    import tempfile
    from urllib import request as url_request
    from dashscope.audio.qwen_tts import SpeechSynthesizer

    result = SpeechSynthesizer.call(
        model=INTERRUPT_PROMPT_MODEL,
        text=INTERRUPT_PROMPT_TEXT,
        voice=INTERRUPT_PROMPT_VOICE,
        sample_rate=SEND_SAMPLE_RATE,
    )
    if result.output is None:
        raise RuntimeError(f"TTS failed: {result.message}")

    audio_url = result.output.get("audio", {}).get("url")
    if not audio_url:
        raise RuntimeError("TTS returned no audio URL")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    url_request.urlretrieve(audio_url, tmp_path)

    import soundfile as sf_local
    data, sr = sf_local.read(tmp_path, dtype="float32")
    os.remove(tmp_path)

    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SEND_SAMPLE_RATE:
        import math
        g = math.gcd(int(sr), SEND_SAMPLE_RATE)
        data = scipy_signal.resample_poly(data, SEND_SAMPLE_RATE // g, int(sr) // g)

    pcm_int16 = np.clip(data * 32767, -32768, 32767).astype(np.int16)
    pcm = _trim_trailing_silence(pcm_int16.tobytes())

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(pcm)
    dur = len(pcm) / (SEND_SAMPLE_RATE * 2)
    print(f"[Prompt] Generated: {len(pcm)} bytes (~{dur:.2f}s @ 16kHz)")
    return pcm


async def generate_prompt_v2_audio(force: bool = False) -> bytes:
    """生成方向1的提示语 PCM16LE @ 16kHz（更明确的指令版本）。"""
    if not force and (PAPER_PROMPT_DIR / "prompt_v2.pcm").is_file():
        return (PAPER_PROMPT_DIR / "prompt_v2.pcm").read_bytes()
    cache_path = PROMPT_CACHE_DIR / "prompt_v2.pcm"

    if cache_path.exists() and not force:
        print(f"[Prompt] V2 cache hit: {cache_path} ({cache_path.stat().st_size} bytes)")
        return cache_path.read_bytes()

    print("[Prompt] Generating prompt_v2 via qwen3-tts-flash...")
    import tempfile
    from urllib import request as url_request
    from dashscope.audio.qwen_tts import SpeechSynthesizer

    result = SpeechSynthesizer.call(
        model=INTERRUPT_PROMPT_MODEL,
        text=PROMPT_V2_TEXT,
        voice=INTERRUPT_PROMPT_VOICE,
        sample_rate=SEND_SAMPLE_RATE,
    )
    if result.output is None:
        raise RuntimeError(f"TTS failed: {result.message}")

    audio_url = result.output.get("audio", {}).get("url")
    if not audio_url:
        raise RuntimeError("TTS returned no audio URL")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    url_request.urlretrieve(audio_url, tmp_path)

    import soundfile as sf_local
    data, sr = sf_local.read(tmp_path, dtype="float32")
    os.remove(tmp_path)

    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SEND_SAMPLE_RATE:
        import math
        g = math.gcd(int(sr), SEND_SAMPLE_RATE)
        data = scipy_signal.resample_poly(data, SEND_SAMPLE_RATE // g, int(sr) // g)

    pcm_int16 = np.clip(data * 32767, -32768, 32767).astype(np.int16)
    pcm = _trim_trailing_silence(pcm_int16.tobytes())

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(pcm)
    dur = len(pcm) / (SEND_SAMPLE_RATE * 2)
    print(f"[Prompt] V2 generated: {len(pcm)} bytes (~{dur:.2f}s @ 16kHz)")
    return pcm


async def _generate_prompt_pcm(text: str, cache_name: str, force: bool = False) -> bytes:
    """通用提示语生成：TTS → PCM16LE @ 16kHz，带缓存。"""
    paper_prompt = PAPER_PROMPT_DIR / f"{cache_name}.pcm"
    if not force and paper_prompt.is_file():
        return paper_prompt.read_bytes()
    cache_path = PROMPT_CACHE_DIR / f"{cache_name}.pcm"
    if cache_path.exists() and not force:
        print(f"[Prompt] Cache hit: {cache_path} ({cache_path.stat().st_size} bytes)")
        return cache_path.read_bytes()

    print(f"[Prompt] Generating {cache_name} via qwen3-tts-flash...")
    import tempfile
    from urllib import request as url_request
    from dashscope.audio.qwen_tts import SpeechSynthesizer

    result = SpeechSynthesizer.call(
        model=INTERRUPT_PROMPT_MODEL,
        text=text,
        voice=INTERRUPT_PROMPT_VOICE,
        sample_rate=SEND_SAMPLE_RATE,
    )
    if result.output is None:
        raise RuntimeError(f"TTS failed: {result.message}")
    audio_url = result.output.get("audio", {}).get("url")
    if not audio_url:
        raise RuntimeError("TTS returned no audio URL")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    url_request.urlretrieve(audio_url, tmp_path)

    import soundfile as sf_local
    data, sr = sf_local.read(tmp_path, dtype="float32")
    os.remove(tmp_path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SEND_SAMPLE_RATE:
        import math
        g = math.gcd(int(sr), SEND_SAMPLE_RATE)
        data = scipy_signal.resample_poly(data, SEND_SAMPLE_RATE // g, int(sr) // g)

    pcm_int16 = np.clip(data * 32767, -32768, 32767).astype(np.int16)
    pcm = _trim_trailing_silence(pcm_int16.tobytes())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(pcm)
    dur = len(pcm) / (SEND_SAMPLE_RATE * 2)
    print(f"[Prompt] {cache_name}: {len(pcm)} bytes (~{dur:.2f}s @ 16kHz)")
    return pcm


async def generate_prompt_ablation_p1_audio(force: bool = False) -> bytes:
    """生成 P1 自然陈述提示语。"""
    return await _generate_prompt_pcm(
        PROMPT_ABLATION_P1_TEXT, "prompt_ablation_p1", force
    )


async def generate_prompt_ablation_p3_audio(
    force: bool = False,
) -> tuple[bytes, bytes]:
    """生成 P3 前后包裹提示语，返回 (pre_pcm, post_pcm)。"""
    pre_pcm = await _generate_prompt_pcm(
        PROMPT_ABLATION_P3_PRE_TEXT, "prompt_ablation_p3_pre", force
    )
    post_pcm = await _generate_prompt_pcm(
        PROMPT_ABLATION_P3_POST_TEXT, "prompt_ablation_p3_post", force
    )
    return pre_pcm, post_pcm




def _trim_trailing_silence(pcm_bytes: bytes, threshold: int = 100) -> bytes:
    samples = np.frombuffer(pcm_bytes, dtype="<i2")
    last = len(samples) - 1
    while last >= 0 and abs(int(samples[last])) <= threshold:
        last -= 1
    end = min(last + 800, len(samples))  # 保留 50ms (800 samples @16kHz)
    return samples[:end].tobytes()


# ═══════════════════════════════════════════════════════
# CLI 工具
# ═══════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BASE_DIR = str(PROJECT_ROOT / "raa_bench/data")
DEFAULT_TASK = "raa"


def build_arg_parser(description: str, default_output_subdir: str = None):
    import argparse

    default_output = None
    if default_output_subdir:
        default_output = str(PROJECT_ROOT / "raa_bench/out" / default_output_subdir)

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR,
                        help=f"数据集根目录 (default: {DEFAULT_BASE_DIR})")
    parser.add_argument("--task", default=DEFAULT_TASK,
                        help=f"任务子目录名 (default: {DEFAULT_TASK})")
    parser.add_argument("--sample", default=None, help="样本 ID 或通配符，例如 raa_A_001")
    parser.add_argument("--sample-file", type=Path, help="JSON 样本 ID 列表")
    parser.add_argument("--start", type=int, default=None,
                        help="起始样本编号（含）")
    parser.add_argument("--end", type=int, default=None,
                        help="结束样本编号（含）")
    parser.add_argument("--prefix", default="", help="input.wav 文件前缀")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 output.wav")
    parser.add_argument("--output-dir", default=default_output,
                        help=f"输出目录 (default: {default_output})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"DashScope 模型 (default: {DEFAULT_MODEL})")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help=f"语音 (default: {DEFAULT_VOICE})")
    parser.add_argument("--limit", type=int, default=None,
                        help="最多跑几个样本（如 --limit 10）")
    return parser


def discover_samples(base_dir: str, task: str = None, prefix: str = "",
                     sample: str = None, *, start: int = None, end: int = None,
                     limit: int = None, sample_file: Path = None) -> List[str]:
    from glob import glob
    base_dir = os.path.expanduser(base_dir)
    sample_glob = sample if sample else "*"
    if task:
        pattern = os.path.join(base_dir, task, sample_glob, f"{prefix}input.wav")
    else:
        pattern = os.path.join(base_dir, sample_glob, f"{prefix}input.wav")
    files = sorted(glob(pattern))
    if sample_file is not None:
        with sample_file.open(encoding="utf-8") as file:
            sample_ids = set(json.load(file))
        missing = sample_ids - {Path(path).parent.name for path in files}
        if missing:
            raise ValueError(f"Samples in the run plan are missing: {sorted(missing)}")
        files = [path for path in files if Path(path).parent.name in sample_ids]
    if start is not None or end is not None:
        lower = 1 if start is None else start
        upper = float("inf") if end is None else end
        files = [
            path for path in files
            if (suffix := Path(path).parent.name.rsplit("_", 1)[-1]).isdigit()
            and lower <= int(suffix) <= upper
        ]
    return files[:limit]


def resolve_output_path(input_wav: str, base_dir: str, output_dir: str = None) -> str:
    if not output_dir:
        return os.path.join(os.path.dirname(input_wav), "output.wav")
    rel = os.path.relpath(os.path.dirname(input_wav), base_dir)
    out_sample_dir = os.path.join(output_dir, rel)
    os.makedirs(out_sample_dir, exist_ok=True)
    return os.path.join(out_sample_dir, "output.wav")


def copy_metadata(input_wav: str, output_wav: str):
    src_dir = os.path.dirname(input_wav)
    dst_dir = os.path.dirname(output_wav)
    if os.path.normpath(src_dir) == os.path.normpath(dst_dir):
        return
    for name in ("interrupt.json",):
        src = os.path.join(src_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
