#!/usr/bin/env python3
"""
DashScope Realtime API 基线推理脚本。

使用预定时间戳主动打断（response.cancel），但不注入上下文。
与优化版的唯一区别：打断后直接发送剩余音频，不注入已播放音频和提示语。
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
    resample_to_16k, load_audio_chunks,
    build_arg_parser, discover_samples,
    resolve_output_path, copy_metadata,
)


async def process_single_file(input_wav: str, output_wav: str,
                               api_key: str, model: str, voice: str) -> bool:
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

    recorder = SynchronizedRecorder(RECEIVE_SAMPLE_RATE, duration, output_wav)
    recorder_task = asyncio.create_task(recorder.run())

    generating = False
    text_suppressed = False
    sender_done = False
    audio_bytes_total = [0]

    async def sender():
        nonlocal sender_done, generating, text_suppressed
        chunk_dur = CHUNK_SIZE / SEND_SAMPLE_RATE

        for i, chunk in enumerate(chunks):
            if i == interrupt_start_idx:
                print(f"[Sender] === Interrupt point (chunk {i}) ===")

                await asyncio.sleep(0.05)

                if generating:
                    await session.cancel_response()
                    text_suppressed = True
                    generating = False

                recorder.interrupt()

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
                    pcm = base64.b64decode(audio_b64)
                    audio_bytes_total[0] += len(pcm)
                    await recorder.add(pcm)

            elif t == "response.created":
                text_suppressed = False
                generating = True
                print("[Receiver] New response started")

            elif t == "input_audio_buffer.speech_started":
                pass

            elif t in ("response.done", "response.completed"):
                if not text_suppressed:
                    generating = False
                    print("[Receiver] Response done")

            elif t in ("response.cancelled", "response.canceled"):
                generating = False
                print("[Receiver] Response cancelled")

            elif t == "error":
                err = evt.get("error", {})
                print(f"[ERROR] {err.get('code', '')}: {err.get('message', '')}")

            elif t in ("connection.closed", "connection.error"):
                print(f"[Receiver] Connection lost: {t}")
                break

            else:
                print(f"[Receiver] Event: {t}")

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

    audio_sec = audio_bytes_total[0] / 2 / RECEIVE_SAMPLE_RATE
    print(f"[INFO] Model audio received: {audio_sec:.2f}s ({audio_bytes_total[0]} bytes)")
    print(f"[INFO] Saved {output_wav}")
    return True


async def batch_process(args):
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY not set. Configure in raa_bench/.env")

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
                f, out_wav, api_key, args.model, args.voice
            ):
                success += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            traceback.print_exc()

    print(f"\n{'='*60}\nDone. {success}/{len(files)} succeeded.")


if __name__ == "__main__":
    parser = build_arg_parser("DashScope 基线推理（原生 barge-in）",
                              default_output_subdir="baseline")
    asyncio.run(batch_process(parser.parse_args()))
