#!/usr/bin/env python3
"""Verify the frozen four-voice GCM-Bench inputs without network access."""
import argparse
import hashlib
import json
import re
import wave
from itertools import product
from pathlib import Path


VOICES = "ABCD"
OPERATIONS = ("elaborate", "next", "confirm")
DELAYS = (12, 16, 20)
METADATA_KEYS = (
    "sample_id", "base_sample_id", "voice_label", "user_audio_voice",
    "scenario_id", "delay_seconds", "interrupt_type", "timestamp",
)


def validate(data_dir):
    samples = json.loads((data_dir / "samples.json").read_text(encoding="utf-8"))
    scenarios = json.loads((data_dir / "scenarios.json").read_text(encoding="utf-8"))
    scenario_ids = {row["id"] for row in scenarios}
    if len(scenarios) != 12 or len(scenario_ids) != 12:
        raise ValueError("Expected 12 distinct list scenarios.")

    expected = set(product(VOICES, scenario_ids, DELAYS, OPERATIONS))
    observed = set()
    sample_ids = set()
    voices = {}
    for row in samples:
        sample_id = row["sample_id"]
        if not re.fullmatch(r"raa_[A-D]_[0-9]{3}", sample_id) or sample_id in sample_ids:
            raise ValueError(f"Invalid or duplicate sample ID: {sample_id}")
        sample_ids.add(sample_id)
        voice = row["voice_label"]
        if sample_id != f"raa_{voice}_{row['base_sample_id'].rsplit('_', 1)[-1]}":
            raise ValueError(f"Sample and voice IDs disagree: {sample_id}")
        if voices.setdefault(voice, row["user_audio_voice"]) != row["user_audio_voice"]:
            raise ValueError(f"Voice model disagrees for sample: {sample_id}")
        coordinates = (voice, row["scenario_id"], row["delay_seconds"], row["interrupt_type"])
        if coordinates not in expected or coordinates in observed:
            raise ValueError(f"Unexpected or duplicate combination: {coordinates}")
        observed.add(coordinates)

        directory = data_dir / "raa" / sample_id
        records = json.loads((directory / "interrupt.json").read_text(encoding="utf-8"))
        if len(records) != 1 or any(records[0].get(key) != row[key] for key in METADATA_KEYS):
            raise ValueError(f"Annotation and manifest disagree: {sample_id}")
        if not all(records[0].get(key) for key in ("context", "interrupt", "user_audio_model")):
            raise ValueError(f"Missing text or TTS model: {sample_id}")

        audio_path = directory / "input.wav"
        if hashlib.sha256(audio_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"WAV SHA-256 mismatch: {sample_id}")
        with wave.open(str(audio_path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError(f"Input must be 16 kHz mono PCM16: {sample_id}")
            duration = audio.getnframes() / audio.getframerate()
        start, end = row["timestamp"]
        if not 0 <= start < end <= duration:
            raise ValueError(f"Invalid interruption time: {sample_id}")

    on_disk = {path.parent.name for path in (data_dir / "raa").glob("*/input.wav")}
    if observed != expected or sample_ids != on_disk or len(set(voices.values())) != 4:
        raise ValueError("Expected exactly 432 inputs covering all four-voice combinations.")
    return len(sample_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    count = validate(args.data_dir)
    print(f"GCM-Bench data valid: {count} inputs, 12 scenarios, 4 user voices.")


if __name__ == "__main__":
    main()
