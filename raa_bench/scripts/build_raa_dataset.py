#!/usr/bin/env python3
"""
Build RAA dataset: 12 scenarios x 3 delay times x 3 interrupts = 108 samples.

Uses qwen3-tts-flash for English speech synthesis, outputs 16kHz mono WAV + interrupt.json.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path
from urllib import request as url_request

import dashscope
import numpy as np
import soundfile as sf
import scipy.io.wavfile as wavfile
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR.parent / "data" / "raa"
SCENARIOS_PATH = DATASET_DIR.parent / "scenarios.json"
SAMPLES_PATH = DATASET_DIR.parent / "samples.json"

TARGET_SR = 16000
TAIL_SILENCE_SEC = 15

INTERRUPTS = [
    {"type": "elaborate", "text": "Tell me more about this one"},
    {"type": "next", "text": "I already know this one. What's the next one?"},
    {"type": "confirm", "text": "I didn't catch that, say it again"},
]

DELAYS = [12, 16, 20]

TTS_VOICE = "Cherry"
TTS_MODEL = "qwen3-tts-flash"


EXCLUDE_CATEGORIES = {"recommend", "methods"}


def load_scenarios():
    with open(SCENARIOS_PATH) as f:
        all_scenarios = json.load(f)
    return [s for s in all_scenarios if s["category"] not in EXCLUDE_CATEGORIES]


def generate_samples(scenarios):
    samples = []
    idx = 1
    for sc in scenarios:
        for delay in DELAYS:
            for intr in INTERRUPTS:
                samples.append({
                    "sample_id": f"raa_{idx:03d}",
                    "scenario_id": sc["id"],
                    "context": sc["context"],
                    "delay_seconds": delay,
                    "interrupt_type": intr["type"],
                    "interrupt_text": intr["text"],
                })
                idx += 1
    return samples


def synthesize_dashscope_tts(text, voice=TTS_VOICE):
    from dashscope.audio.qwen_tts import SpeechSynthesizer

    result = SpeechSynthesizer.call(
        model=TTS_MODEL,
        text=text,
        voice=voice,
        sample_rate=TARGET_SR,
    )
    if result.output is None:
        raise RuntimeError(f"TTS failed: {result.message}")

    audio_url = result.output.get("audio", {}).get("url")
    if not audio_url:
        raise RuntimeError("TTS returned no audio URL")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    url_request.urlretrieve(audio_url, tmp_path)

    data, sr = sf.read(tmp_path, dtype="float32")
    os.unlink(tmp_path)

    if data.ndim > 1:
        data = data.mean(axis=1)

    if sr != TARGET_SR:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(int(sr), TARGET_SR)
        data = resample_poly(data, TARGET_SR // g, int(sr) // g)

    return data


TARGET_PEAK = 0.7
TAIL_PAD_SEC = 0.3


def trim_silence(pcm_float, threshold=0.005, min_samples=1600):
    abs_pcm = np.abs(pcm_float)
    above = np.where(abs_pcm > threshold)[0]
    if len(above) == 0:
        return pcm_float[:min_samples]
    end = above[-1] + 1
    end = max(end, min_samples)
    trimmed = pcm_float[:end]
    pad = np.zeros(int(TAIL_PAD_SEC * TARGET_SR), dtype=trimmed.dtype)
    return np.concatenate([trimmed, pad])


def normalize_peak(pcm_float, target=TARGET_PEAK):
    peak = np.max(np.abs(pcm_float))
    if peak < 1e-6:
        return pcm_float
    return pcm_float * (target / peak)


def float_to_int16(wav_float):
    wav_float = np.clip(wav_float, -1.0, 1.0)
    return (wav_float * 32767).astype(np.int16)


def build_input_wav(context_pcm, interrupt_pcm, delay_seconds):
    silence_delay = np.zeros(int(delay_seconds * TARGET_SR), dtype=np.int16)
    silence_tail = np.zeros(int(TAIL_SILENCE_SEC * TARGET_SR), dtype=np.int16)
    full = np.concatenate([context_pcm, silence_delay, interrupt_pcm, silence_tail])
    return full


def compute_timestamp(context_pcm, interrupt_pcm, delay_seconds):
    context_dur = len(context_pcm) / TARGET_SR
    start = context_dur + delay_seconds
    end = start + len(interrupt_pcm) / TARGET_SR
    return [round(start, 3), round(end, 3)]


def main():
    load_dotenv(SCRIPT_DIR.parent / ".env")
    dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
    if not dashscope.api_key:
        raise RuntimeError("DASHSCOPE_API_KEY not set in .env")

    parser = argparse.ArgumentParser(description="Build RAA dataset")
    parser.add_argument("--scenarios", type=int, nargs="+",
                        help="Only build specific scenarios (1-based index)")
    args = parser.parse_args()

    print("=" * 60)
    print("RAA Dataset Builder")
    print("=" * 60)

    scenarios = load_scenarios()
    print(f"Loaded {len(scenarios)} scenarios")

    all_samples = generate_samples(scenarios)
    with open(SAMPLES_PATH, "w") as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)
    print(f"Generated {len(all_samples)} sample combinations -> {SAMPLES_PATH}")

    if args.scenarios:
        selected_ids = set()
        for n in args.scenarios:
            selected_ids.add(scenarios[n - 1]["id"])
        samples = [s for s in all_samples if s["scenario_id"] in selected_ids]
        print(f"Filtered to scenarios {args.scenarios}, {len(samples)} samples")
    else:
        samples = all_samples

    tts_cache = {}

    def get_tts(text):
        if text not in tts_cache:
            wav_float = synthesize_dashscope_tts(text)
            wav_float = trim_silence(wav_float)
            wav_float = normalize_peak(wav_float)
            tts_cache[text] = float_to_int16(wav_float)
        return tts_cache[text]

    print(f"\nBuilding {len(samples)} samples...")
    success = 0
    for i, sample in enumerate(samples):
        sample_dir = DATASET_DIR / sample["sample_id"]
        sample_dir.mkdir(parents=True, exist_ok=True)

        context_pcm = get_tts(sample["context"])
        interrupt_pcm = get_tts(sample["interrupt_text"])

        full_wav = build_input_wav(context_pcm, interrupt_pcm, sample["delay_seconds"])
        timestamp = compute_timestamp(context_pcm, interrupt_pcm, sample["delay_seconds"])

        wav_path = sample_dir / "input.wav"
        wavfile.write(str(wav_path), TARGET_SR, full_wav)

        meta = [{
            "context": sample["context"],
            "interrupt": sample["interrupt_text"],
            "timestamp": timestamp,
            "interrupt_type": sample["interrupt_type"],
            "scenario_id": sample["scenario_id"],
            "delay_seconds": sample["delay_seconds"],
        }]
        meta_path = sample_dir / "interrupt.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        success += 1
        if (i + 1) % 16 == 0 or i == 0:
            dur = len(full_wav) / TARGET_SR
            print(f"  [{i+1:3d}/{len(samples)}] {sample['sample_id']} "
                  f"dur={dur:.1f}s ts={timestamp}")

    print(f"\n{'=' * 60}")
    print(f"Done! {success}/{len(samples)} samples built")
    print(f"Output directory: {DATASET_DIR}")

    ctx_count = len(set(s["context"] for s in samples))
    int_count = len(set(s["interrupt_text"] for s in samples))
    print(f"TTS cache: {len(tts_cache)} unique audio ({ctx_count} contexts + {int_count} interrupt texts)")


if __name__ == "__main__":
    main()
