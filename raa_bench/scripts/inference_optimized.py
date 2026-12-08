#!/usr/bin/env python3
"""
DashScope Realtime API 优化推理脚本。

打断时注入 [已播放模型音频 + 提示语 PCM + 用户打断] 上下文，
让模型理解用户实际听到了哪部分，从而锚定到正确的 item。
"""
import os
import sys
import asyncio
import base64
import json
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dashscope_common import (
    SEND_SAMPLE_RATE, RECEIVE_SAMPLE_RATE, CHUNK_SIZE,
    SynchronizedRecorder, DashScopeSession,
    resample_to_16k, load_audio_chunks, resample_24k_to_16k,
    generate_prompt_audio, generate_prompt_v2_audio,
    generate_prompt_ablation_p1_audio, generate_prompt_ablation_p3_audio,
    build_arg_parser, discover_samples,
    resolve_output_path, copy_metadata,
)


async def process_single_file(input_wav: str, output_wav: str,
                               api_key: str, model: str, voice: str,
                               prompt_pcm: bytes,
                               inject_mode: str = "default",
                               prompt_v2_pcm: bytes = None,
                               prompt_p1_pcm: bytes = None,
                               prompt_p3_pre_pcm: bytes = None,
                               prompt_p3_post_pcm: bytes = None,
                               context_seconds: float = 5.0) -> bool:
    input_path = Path(input_wav)
    if not input_path.exists():
        print(f"[ERROR] {input_wav} not found")
        return False

    interrupt_json_path = os.path.join(os.path.dirname(input_wav), "interrupt.json")
    if not os.path.exists(interrupt_json_path):
        print(f"[ERROR] interrupt.json not found in {os.path.dirname(input_wav)}")
        return False
    with open(interrupt_json_path) as f:
        meta = json.load(f)
    interrupt_start = meta[0]["timestamp"][0]
    interrupt_start_idx = int(interrupt_start * SEND_SAMPLE_RATE / CHUNK_SIZE)
    print(f"[INFO] Interrupt at t={interrupt_start:.2f}s (chunk idx={interrupt_start_idx})")

    wav16k_path, duration = resample_to_16k(input_path, Path(output_wav).with_name("input_16k_mono.wav"))
    chunks = load_audio_chunks(wav16k_path)
    print(f"[INFO] {len(chunks)} chunks, duration={duration:.2f}s")

    session = DashScopeSession(api_key, model=model, voice=voice)
    await session.connect()

    recorder = SynchronizedRecorder(
        RECEIVE_SAMPLE_RATE, duration, output_wav,
        keep_ring_buffer=True,
        ring_seconds=10.5 if inject_mode == "shifted_p1" else max(5.0, context_seconds),
    )
    recorder_task = asyncio.create_task(recorder.run())

    generating = False
    text_suppressed = False
    sender_done = False
    context_injected = False

    async def sender():
        nonlocal sender_done, generating, text_suppressed, context_injected
        chunk_dur = CHUNK_SIZE / SEND_SAMPLE_RATE

        for i, chunk in enumerate(chunks):
            if i == interrupt_start_idx and not context_injected:
                context_injected = True
                print(f"[Sender] === Interrupt point (chunk {i}) ===")

                await asyncio.sleep(0.05)

                if generating:
                    await session.cancel_response()
                    text_suppressed = True
                    generating = False

                recorder.interrupt()

                model_audio_24k = recorder.get_recent_audio(context_seconds)
                if inject_mode == "shifted_p1":
                    history = recorder.get_recent_audio(10.0)
                    window_bytes = 5 * RECEIVE_SAMPLE_RATE * 2
                    model_audio_24k = history[:-window_bytes] if len(history) >= 2 * window_bytes else b""
                    if not model_audio_24k:
                        print("[Sender] Shifted replay unavailable")
                model_audio_16k = None
                if model_audio_24k:
                    model_audio_16k = resample_24k_to_16k(model_audio_24k)
                    dur = len(model_audio_16k) / 2 / SEND_SAMPLE_RATE
                    print(f"[Sender] Model context: {dur:.2f}s @ 16kHz (mode={inject_mode})")

                if inject_mode == "prompt_p3":
                    if prompt_p3_pre_pcm:
                        dur = len(prompt_p3_pre_pcm) / 2 / SEND_SAMPLE_RATE
                        print(f"[Sender] Injecting prompt_p3 pre: {dur:.2f}s")
                        await session.send_audio(prompt_p3_pre_pcm)
                    if model_audio_16k:
                        await session.send_audio(model_audio_16k)
                    if prompt_p3_post_pcm:
                        dur = len(prompt_p3_post_pcm) / 2 / SEND_SAMPLE_RATE
                        print(f"[Sender] Injecting prompt_p3 post: {dur:.2f}s")
                        await session.send_audio(prompt_p3_post_pcm)
                elif inject_mode == "prompt_v2":
                    if model_audio_16k:
                        await session.send_audio(model_audio_16k)
                    if prompt_v2_pcm:
                        dur = len(prompt_v2_pcm) / 2 / SEND_SAMPLE_RATE
                        print(f"[Sender] Injecting {inject_mode}: {dur:.2f}s")
                        await session.send_audio(prompt_v2_pcm)
                elif inject_mode == "only_audio":
                    if model_audio_16k:
                        await session.send_audio(model_audio_16k)
                elif inject_mode in ("prompt_p1", "shifted_p1"):
                    if model_audio_16k:
                        await session.send_audio(model_audio_16k)
                    if prompt_p1_pcm and (inject_mode == "prompt_p1" or model_audio_16k):
                        dur = len(prompt_p1_pcm) / 2 / SEND_SAMPLE_RATE
                        print(f"[Sender] Injecting {inject_mode}: {dur:.2f}s")
                        await session.send_audio(prompt_p1_pcm)
                else:
                    if model_audio_16k:
                        await session.send_audio(model_audio_16k)
                    if prompt_pcm:
                        dur = len(prompt_pcm) / 2 / SEND_SAMPLE_RATE
                        print(f"[Sender] Injecting prompt: {dur:.2f}s")
                        await session.send_audio(prompt_pcm)

            await session.send_audio(chunk)
            await asyncio.sleep(chunk_dur)

        sender_done = True
        print(f"[Sender] Done ({len(chunks)} chunks)")

    async def receiver():
        nonlocal generating, text_suppressed
        last_activity = time.time()

        while True:
            evt = await session.get_event(timeout=1.0)
            if evt is None:
                if sender_done and not generating \
                        and time.time() - last_activity > 5.0:
                    break
                continue

            t = evt.get("type", "")
            last_activity = time.time()

            if t in ("response.audio.delta", "response.output_audio.delta"):
                if text_suppressed:
                    continue
                generating = True
                audio_b64 = evt.get("delta") or evt.get("audio") or ""
                if audio_b64:
                    await recorder.add(base64.b64decode(audio_b64))

            elif t == "response.created":
                text_suppressed = False
                generating = True
                print("[Receiver] New response started")

            elif t == "input_audio_buffer.speech_started":
                # 优化版使用 interrupt.json 时间戳做确定性控制，忽略 VAD 事件
                pass

            elif t in ("response.done", "response.completed"):
                if not text_suppressed:
                    generating = False
                    print("[Receiver] Response done")

            elif t in ("response.cancelled", "response.canceled"):
                generating = False

            elif t == "error":
                err = evt.get("error", {})
                print(f"[ERROR] {err.get('code', '')}: {err.get('message', '')}")

            elif t in ("connection.closed", "connection.error"):
                print(f"[Receiver] Connection lost: {t}")
                break

    sender_task = asyncio.create_task(sender())
    receiver_task = asyncio.create_task(receiver())

    await sender_task
    try:
        await asyncio.wait_for(receiver_task, timeout=30.0)
    except asyncio.TimeoutError:
        print("[Timeout] Receiver timed out (30s)")
        receiver_task.cancel()

    recorder.stop()
    await recorder_task
    await session.close()

    if wav16k_path.exists():
        os.remove(wav16k_path)

    print(f"[INFO] Saved {output_wav}")
    return True


async def batch_process(args):
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY not set. Configure in raa_bench/.env")

    inject_mode = getattr(args, "inject_mode", "prompt_p1")
    context_seconds = getattr(args, "context_seconds", 5.0)

    prompt_pcm = None
    prompt_v2_pcm = None
    prompt_p1_pcm = None
    prompt_p3_pre_pcm, prompt_p3_post_pcm = None, None
    if inject_mode == "default":
        prompt_pcm = await generate_prompt_audio()
    elif inject_mode == "prompt_v2":
        prompt_v2_pcm = await generate_prompt_v2_audio()
    elif inject_mode in ("prompt_p1", "shifted_p1"):
        prompt_p1_pcm = await generate_prompt_ablation_p1_audio()
    elif inject_mode == "prompt_p3":
        prompt_p3_pre_pcm, prompt_p3_post_pcm = (
            await generate_prompt_ablation_p3_audio()
        )

    print(f"Inject mode: {inject_mode}, context: {context_seconds}s")

    files = discover_samples(args.base_dir, args.task, args.prefix, args.sample,
                             start=args.start, end=args.end, limit=args.limit,
                             sample_file=args.sample_file)
    print(f"Found {len(files)} sample(s).")

    success = 0
    for i, f in enumerate(files):
        print(f"\n{'='*60}\n[{i+1}/{len(files)}] {f}")
        out_wav = resolve_output_path(f, args.base_dir, args.output_dir)
        copy_metadata(f, out_wav)
        if os.path.exists(out_wav) and not args.overwrite:
            print("  Skip (output exists, use --overwrite)")
            success += 1
            continue
        try:
            if await process_single_file(
                f, out_wav, api_key, args.model, args.voice, prompt_pcm,
                inject_mode=inject_mode,
                prompt_v2_pcm=prompt_v2_pcm,
                prompt_p1_pcm=prompt_p1_pcm,
                prompt_p3_pre_pcm=prompt_p3_pre_pcm,
                prompt_p3_post_pcm=prompt_p3_post_pcm,
                context_seconds=context_seconds,
            ):
                success += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            traceback.print_exc()

    print(f"\n{'='*60}\nDone. {success}/{len(files)} succeeded.")


if __name__ == "__main__":
    parser = build_arg_parser("DashScope 优化推理（上下文注入）",
                              default_output_subdir="optimized")
    parser.add_argument(
        "--inject-mode",
        choices=["default", "prompt_p1", "prompt_v2", "prompt_p3", "only_audio", "shifted_p1"],
        default="prompt_p1",
        help="论文主实验使用 prompt_p1，组件对照使用 only_audio 或 shifted_p1",
    )
    parser.add_argument("--context-seconds", type=float, default=5.0,
                        help="注入模型音频时长（秒），默认5.0")
    args = parser.parse_args()
    asyncio.run(batch_process(args))
