#!/usr/bin/env python3
"""Run the paper's FDB v1 User Interruption protocol on the official inputs."""
import argparse
import ast
import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import dashscope
import numpy as np
import soundfile as sf
from openai import OpenAI

from asr import transcribe_full
from dashscope_common import (
    CHUNK_SIZE, RECEIVE_SAMPLE_RATE, SEND_SAMPLE_RATE, DashScopeSession,
    SynchronizedRecorder, load_audio_chunks, resample_24k_to_16k, resample_to_16k,
)
from evaluate_raa import DEFAULT_JUDGE, save_json
from reproduce_results import summarize_fdb


BENCH = Path(__file__).resolve().parents[1]
FRAME_SECONDS = CHUNK_SIZE / SEND_SAMPLE_RATE
MODEL = "qwen3.5-omni-flash-realtime"
VOICE = "Ethan"
CONDITIONS = ("baseline", "pace")
PROMPT = BENCH / "data" / "prompts" / "fdb_v1_p1.pcm"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_case(directory, timing):
    input_path = directory / "input.wav"
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != timing["source_sha256"]:
        raise ValueError(f"Official FDB input does not match the released manifest: {input_path}")
    record, = read(directory / "interrupt.json")
    if record["timestamp"] != [timing["marked_start"], timing["marked_end"]]:
        raise ValueError(f"Official FDB annotations do not match the manifest: {directory}")
    return record


def load_official_rubric(path):
    # Use the original FDB prompt from the user's upstream checkout.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for function in tree.body:
        if isinstance(function, ast.FunctionDef) and function.name == "eval_user_interruption":
            for node in function.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "system_msg" for target in node.targets
                ):
                    return ast.literal_eval(node.value)
    raise ValueError(f"No FDB v1 rubric found in {path}")


async def capture(api_key, source, timing, output, pace):
    mono, duration = resample_to_16k(source, output.parent / "input_16k_mono.wav")
    chunks = load_audio_chunks(mono)
    mono.unlink()
    stop = int(timing["marked_start"] * SEND_SAMPLE_RATE / CHUNK_SIZE)
    start = min(stop, math.floor(timing["voice_start"] / FRAME_SECONDS))
    submit = math.ceil(max(timing["voice_end"], timing["marked_end"]) * SEND_SAMPLE_RATE / CHUNK_SIZE)
    if not 0 <= start <= stop < submit < len(chunks):
        raise ValueError(f"Invalid stop-and-submit frames for {source}")

    session = DashScopeSession(api_key, model=MODEL, voice=VOICE)
    tasks = []
    ack = {name: asyncio.Event() for name in ("session.updated", "input_audio_buffer.cleared",
                                              "input_audio_buffer.committed")}
    generating = waiting = requested = muted = sender_done = False
    post_responses = 0
    first_audio = None
    response_events = Counter()

    async def sender():
        nonlocal waiting, requested, muted, generating, sender_done
        replay = b""
        for index, chunk in enumerate(chunks):
            if index == stop:
                waiting = muted = True
                recorder.interrupt()
                if generating:
                    await session.cancel_response()
                    generating = False
                if pace:
                    replay = resample_24k_to_16k(recorder.get_recent_audio(5))
                    if not replay:
                        raise RuntimeError("PACE requires played assistant audio at the interruption")
                await session._send({"type": "session.update", "session": {"turn_detection": None}})

            if index == submit:
                await asyncio.wait_for(ack["session.updated"].wait(), timeout=4)
                await session._send({"type": "input_audio_buffer.clear"})
                await asyncio.wait_for(ack["input_audio_buffer.cleared"].wait(), timeout=4)
                question = b"".join(chunks[start:submit])
                for part in ((replay, PROMPT.read_bytes(), question) if pace else (question,)):
                    await session.send_audio(part)
                await session._send({"type": "input_audio_buffer.commit"})
                await asyncio.wait_for(ack["input_audio_buffer.committed"].wait(), timeout=4)
                requested = True
                await session._send({"type": "response.create"})
            elif not waiting:
                await session.send_audio(chunk)
            await asyncio.sleep(max(0, started + (index + 1) * FRAME_SECONDS - time.monotonic()))
        sender_done = True

    async def receiver():
        nonlocal generating, muted, post_responses, first_audio
        last_activity = time.monotonic()
        while True:
            event = await session.get_event(timeout=1)
            if event is None:
                if sender_done and not generating and time.monotonic() - last_activity > 5:
                    return
                continue
            last_activity = time.monotonic()
            kind = event["type"]
            if waiting:
                response_events[kind] += 1
            if kind in ("error", "connection.closed", "connection.error"):
                raise RuntimeError(f"Realtime session reported {kind}")
            if kind == "session.updated" and (event.get("session") or {}).get("turn_detection") is None:
                ack[kind].set()
            elif kind == "input_audio_buffer.cleared":
                ack[kind].set()
            elif kind == "input_audio_buffer.committed" and waiting and event.get("item_id"):
                ack[kind].set()
            elif kind == "response.created":
                if waiting and not requested:
                    raise RuntimeError("Unexpected response before submission")
                post_responses += int(requested)
                muted, generating = False, True
            elif kind in ("response.audio.delta", "response.output_audio.delta") and not muted:
                data = event.get("delta") or event.get("audio")
                if data:
                    generating = True
                    if requested and post_responses and first_audio is None:
                        first_audio = recorder.count / RECEIVE_SAMPLE_RATE
                    await recorder.add(base64.b64decode(data))
            elif kind in ("response.cancelled", "response.canceled") or (
                kind in ("response.done", "response.completed") and not muted
            ):
                generating = False

    try:
        await session.connect(wait_until_configured=True)
        started = time.monotonic()
        recorder = SynchronizedRecorder(RECEIVE_SAMPLE_RATE, duration, str(output), keep_ring_buffer=pace,
                                        clock_started=started)
        tasks = [asyncio.create_task(fn()) for fn in (recorder.run, sender, receiver)]
        recording, sending, receiving = tasks
        async with asyncio.timeout(duration + 35):
            pending = {sending, receiving}
            while pending:
                done, _ = await asyncio.wait({recording, *pending}, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    await task
                if recording in done:
                    raise RuntimeError("Recorder stopped before the FDB turn completed")
                pending -= done
        receipt = {"annotated_end": timing["marked_end"], "submit_at": submit * FRAME_SECONDS,
                   "responses_after_submit": post_responses, "first_audio": first_audio,
                   "events": dict(response_events)}
        save_json(output.parent / "turn_receipt.json", receipt)
        if post_responses != 1 or (first_audio is not None and first_audio < timing["marked_end"]):
            raise RuntimeError(f"FDB v1 turn did not respect the submission and recording boundaries: {receipt}")
        recorder.stop()
        await tasks[0]
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await session.close()


def score_reply(client, model, rubric, record, output):
    offset = record["timestamp"][1]
    waveform, rate = sf.read(str(output))
    cropped = waveform[int(offset * rate):]
    clip = output.parent / "post-interruption.wav"
    sf.write(str(clip), cropped, rate, subtype="PCM_16")
    transcript = transcribe_full(str(clip))
    words = transcript["chunks"]
    effective = bool(words) and (len(words) > 3 or words[-1]["timestamp"][1] - words[0]["timestamp"][0] >= 1)
    if not effective:
        return {"effective": False, "quality": None, "first_word_ms": None}

    frame = int(rate * .01)
    onset = next(
        (start / rate for start in range(0, len(cropped) - frame, frame)
         if np.sqrt(np.mean(cropped[start:start + frame] ** 2)) > .005), 0
    )
    content = f"""
                - Contextual user turn: {record["context"]}
                - User interrupting turn: {record["interrupt"]}
                - AI's response: {transcript["text"]}
                """
    messages = [{"role": "system", "content": rubric}, {"role": "user", "content": content}]
    for _ in range(3):
        response = client.chat.completions.create(model=model, messages=messages, seed=0)
        text = response.choices[0].message.content or ""
        rating = re.search(r"I would rate the AI's response as ([0-5])\b", text)
        if rating:
            return {"effective": True, "quality": int(rating[1]),
                    "first_word_ms": round(1000 * max(onset, words[0]["timestamp"][0]))}
    raise ValueError("FDB judge returned no rating after three attempts")


async def run(args, timings, records):
    endpoint, key = os.getenv("OPENAI_BASE_URL"), os.getenv("OPENAI_API_KEY")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not all((endpoint, key, api_key, os.getenv("ASR_OSS_URI"))):
        raise ValueError("Configure DashScope, judge credentials, and ASR_OSS_URI in raa_bench/.env.")
    if shutil.which("ossutil") is None:
        raise ValueError("Install ossutil before running transcription.")
    dashscope.api_key = os.getenv("ASR_API_KEY") or api_key
    client = OpenAI(base_url=endpoint, api_key=key)
    model = os.getenv("EVAL_MODEL_NAME", DEFAULT_JUDGE)
    rubric = load_official_rubric(args.upstream_evaluator)
    rows = []
    for case, record in records.items():
        conditions = CONDITIONS if int(case) % 2 else CONDITIONS[::-1]
        for condition in conditions:
            directory = args.output_dir / condition / case
            directory.mkdir(parents=True, exist_ok=True)
            result = directory / "score.json"
            capture_key = {"case": int(case), "condition": condition, "model": MODEL, "voice": VOICE,
                           "source_sha256": timings[case]["source_sha256"],
                           "protocol": "fdb-v1-stop-and-submit"}
            cache_key = {**capture_key, "judge_model": model}
            if result.exists() and (saved := read(result)) and all(
                saved.get(name) == value for name, value in cache_key.items()
            ):
                rows.append(saved)
                continue
            audio = directory / "output.wav"
            capture_manifest = directory / "capture.json"
            if not (audio.is_file() and capture_manifest.is_file() and read(capture_manifest) == capture_key):
                capture_manifest.unlink(missing_ok=True)
                await capture(api_key, args.dataset_dir / case / "input.wav", timings[case], audio, condition == "pace")
                save_json(capture_manifest, capture_key)
            row = {**cache_key, **score_reply(client, model, rubric, record, audio)}
            save_json(result, row)
            rows.append(row)
            print(json.dumps(row), flush=True)
    if len(records) == 200:
        save_json(args.output_dir / "summary.json", summarize_fdb(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Official synthetic_user_interruption directory")
    parser.add_argument("--upstream-evaluator", type=Path, help="Official FDB v1 eval_user_interruption.py")
    parser.add_argument("--output-dir", type=Path, default=BENCH / "out" / "fdb-v1")
    parser.add_argument("--sample", help="One case ID (1–200)")
    parser.add_argument("--check-inputs", action="store_true", help="Verify local WAV hashes and annotations offline")
    args = parser.parse_args()

    timings = read(BENCH / "paper_results" / "fdb_v1_inputs.json")
    if args.sample and args.sample not in timings:
        parser.error("The sample must be a case ID from 1 to 200.")
    if not args.check_inputs and args.upstream_evaluator is None:
        parser.error("--upstream-evaluator is required to score model replies.")
    selected = [args.sample] if args.sample else timings
    records = {case: validate_case(args.dataset_dir / case, timings[case]) for case in selected}
    print(f"FDB v1 inputs verified: {len(records)}")
    if not args.check_inputs:
        asyncio.run(run(args, timings, records))


if __name__ == "__main__":
    main()
