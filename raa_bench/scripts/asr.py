#!/usr/bin/env python3
"""Transcribe assistant audio with word-level timestamps."""
import argparse
import json
import os
import re
import subprocess
import time
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
from uuid import uuid4

import dashscope
from dashscope.audio.qwen_asr import QwenTranscription
from dotenv import load_dotenv
from tqdm import tqdm

ASR_MODEL = "qwen3-asr-flash-filetrans"


class NoAuthenticatedRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def signed_oss_url(audio_path, object_uri):
    subprocess.run(
        ["ossutil", "cp", str(audio_path), object_uri, "-f"],
        check=True, capture_output=True, timeout=90,
    )
    signature = subprocess.run(
        ["ossutil", "presign", object_uri, "--expires-duration", "20m"],
        capture_output=True, text=True, timeout=30,
    )
    if signature.returncode:
        signature = subprocess.run(
            ["ossutil", "sign", object_uri, "--timeout", "1200"],
            check=True, capture_output=True, text=True, timeout=30,
        )
    address = next((url for url in re.findall(r'https?://[^\s"<>]+', signature.stdout)
                    if (urlsplit(url).hostname or "").endswith(".aliyuncs.com")), None)
    if address is None:
        raise ValueError("ossutil did not return a signed Alibaba Cloud OSS URL.")
    return urlsplit(address)._replace(scheme="https").geturl()


def async_gateway_transcript(endpoint, audio_url):
    opener = build_opener(NoAuthenticatedRedirect())

    def request(path, payload):
        msg = Request(
            endpoint.rstrip("/") + path, json.dumps(payload).encode(),
            {"Authorization": f"Bearer {dashscope.api_key}", "Content-Type": "application/json"},
        )
        with opener.open(msg, timeout=75) as response:
            return json.load(response)["output"]

    task = request("/audio/transcriptions/jobs", {
        "model": ASR_MODEL,
        "extendParams": {
            "input": {"file_url": audio_url},
            "parameters": {"channel_id": [0], "language_hints": ["en"], "enable_words": True},
        },
    })["task_id"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        time.sleep(2)
        status = request(f"/audio/transcriptions/jobs/{quote(task, safe='')}", {"model": ASR_MODEL})
        state = status.get("task_status")
        if state == "SUCCEEDED":
            return status.get("result", {}).get("transcription_url") or status.get("transcription_url")
        if state in ("FAILED", "CANCELLED", "CANCELED", "UNKNOWN", None):
            raise RuntimeError(f"ASR task status: {state}")
    raise TimeoutError("ASR polling exceeded 180 seconds")


def dashscope_transcript(audio_url):
    task = QwenTranscription.async_call(model=ASR_MODEL, file_url=audio_url, language="en",
                                       channel_id=[0], enable_words=True)
    if task.status_code != HTTPStatus.OK or not task.output:
        raise RuntimeError(f"Could not submit ASR task: HTTP {task.status_code}, {task.code}")
    result = QwenTranscription.wait(task=task.output.task_id, wait_timeout=180)
    if result.status_code != HTTPStatus.OK or result.output.get("task_status") != "SUCCEEDED":
        raise RuntimeError(f"ASR task did not succeed: HTTP {result.status_code}, {result.code}")
    return result.output["result"]["transcription_url"]


def transcribe_full(audio_path):
    prefix = os.getenv("ASR_OSS_URI", "")
    if not prefix.startswith("oss://") or not urlsplit(prefix).netloc:
        raise ValueError("Set ASR_OSS_URI to a writable OSS prefix.")
    object_uri = prefix.rstrip("/") + "/" + uuid4().hex + ".wav"
    try:
        audio_url = signed_oss_url(audio_path, object_uri)
        endpoint = os.getenv("ASR_API_BASE_URL")
        result_url = async_gateway_transcript(endpoint, audio_url) if endpoint else dashscope_transcript(audio_url)
        parsed = urlsplit(result_url or "")
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("ASR did not return a transcript URL")
        with urlopen(parsed._replace(scheme="https").geturl(), timeout=45) as response:
            transcript = json.load(response)
    finally:
        subprocess.run(["ossutil", "rm", object_uri, "-f"], timeout=60, capture_output=True, check=False)

    chunks = [
        {"text": word["text"].strip(), "timestamp": [round(word[key] / 1000, 3)
                                                    for key in ("begin_time", "end_time")]}
        for channel in transcript.get("transcripts", [])
        for sentence in channel.get("sentences", [])
        for word in sentence.get("words", [])
        if word["text"].strip()
    ]
    return {"text": " ".join(chunk["text"] for chunk in chunks), "chunks": chunks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, required=True, help="Inference output root")
    parser.add_argument("--sample", default="*", help="Sample ID or glob such as raa_A_001")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    dashscope.api_key = os.getenv("ASR_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not dashscope.api_key:
        parser.error("Set ASR_API_KEY or DASHSCOPE_API_KEY in raa_bench/.env.")

    paths = sorted(args.root_dir.glob(f"{args.sample}/output.wav"))
    if not paths:
        parser.error(f"No inference recordings found in {args.root_dir}")
    for audio in tqdm(paths):
        output = audio.with_name("output.json")
        if not output.exists() or args.overwrite:
            result = transcribe_full(audio)
            output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
