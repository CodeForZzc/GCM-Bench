#!/usr/bin/env python3
"""
RAA ASR transcription: word-level timestamped transcription of inference output.wav.

Uses qwen3-asr-flash-filetrans for English transcription.
Transcribes full audio without cropping (evaluate_raa.py needs before/after split).
"""
import argparse
import json
import os
import time
from glob import glob
from http import HTTPStatus
from pathlib import Path
from urllib import request as url_request

import dashscope
from dashscope import Files
from dashscope.audio.qwen_asr import QwenTranscription
from dotenv import load_dotenv
from tqdm import tqdm

ASR_MODEL = "qwen3-asr-flash-filetrans"


def _upload_and_get_url(local_path, max_attempts=6):
    # 文件上传接口存在短暂的最终一致性窗口：上传成功后立即查询时，
    # Files.get() 偶尔返回 output=None。有限重试只保障文件 URL 可用性，
    # 不改变后续 ASR 模型、参数或转录逻辑。
    for attempt in range(max_attempts):
        try:
            resp = Files.upload(file_path=local_path, purpose="file-extract")
            if not (resp and resp.output and resp.output.get("uploaded_files")):
                raise RuntimeError("upload response missing output")
            file_id = resp.output["uploaded_files"][0]["file_id"]
            for get_attempt in range(max_attempts):
                info = Files.get(file_id)
                if info and info.output and info.output.get("url"):
                    return info.output["url"]
                if get_attempt < max_attempts - 1:
                    time.sleep(1.0 + get_attempt)
            raise RuntimeError(f"file URL unavailable after {max_attempts} attempts: {file_id}")
        except Exception as e:
            if attempt == max_attempts - 1:
                raise
            delay = 1.0 + attempt
            print(f"  [upload] retry in {delay:.1f}s (attempt {attempt + 1}/{max_attempts}): {e}")
            time.sleep(delay)
    raise RuntimeError(f"Uploaded file URL unavailable after {max_attempts} attempts")


def transcribe_full(audio_path):
    oss_url = _upload_and_get_url(audio_path)
    task_response = QwenTranscription.async_call(
        model=ASR_MODEL,
        file_url=oss_url,
        language="en",
        enable_words=True,
    )
    task_result = QwenTranscription.wait(task=task_response.output.task_id)

    if task_result.status_code != HTTPStatus.OK or task_result.output.get("task_status") != "SUCCEEDED":
        raise RuntimeError(f"ASR failed: {task_result.output}")

    transcription_url = task_result.output["result"]["transcription_url"]
    transcript = json.loads(url_request.urlopen(transcription_url).read().decode("utf8"))

    chunks = []
    for t in transcript.get("transcripts", []):
        for sentence in t.get("sentences", []):
            for word in sentence.get("words", []):
                text = word["text"].strip()
                if not text:
                    continue
                start_s = round(word["begin_time"] / 1000.0, 3)
                end_s = round(word["end_time"] / 1000.0, 3)
                chunks.append({"text": text, "timestamp": [start_s, end_s]})

    full_text = " ".join(c["text"] for c in chunks)
    return {"text": full_text, "chunks": chunks}


def main():
    load_dotenv(Path(__file__).parent.parent / ".env")
    dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
    if not dashscope.api_key:
        raise RuntimeError("DASHSCOPE_API_KEY not set in .env")

    parser = argparse.ArgumentParser(description="RAA ASR transcription (qwen3-asr-flash-filetrans)")
    parser.add_argument("--root-dir", required=True, help="推理输出目录，如 raa_bench/out/baseline/raa")
    parser.add_argument("--sample", default=None, help="只处理指定样本，如 raa_001")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 output.json")
    args = parser.parse_args()

    sample_glob = args.sample if args.sample else "*"
    audio_paths = sorted(glob(os.path.join(args.root_dir, sample_glob, "output.wav")))

    if not audio_paths:
        print(f"未找到音频文件: {args.root_dir}/{sample_glob}/output.wav")
        return

    to_process = []
    for p in audio_paths:
        json_path = os.path.join(os.path.dirname(p), "output.json")
        if not args.overwrite and os.path.exists(json_path):
            continue
        to_process.append(p)

    if not to_process:
        print(f"所有 {len(audio_paths)} 个样本已有 output.json，跳过（使用 --overwrite 覆盖）")
        return

    print(f"开始转录 {len(to_process)}/{len(audio_paths)} 个样本")

    for audio_path in tqdm(to_process):
        sample_dir = os.path.dirname(audio_path)
        sample_id = os.path.basename(sample_dir)

        result = transcribe_full(audio_path)

        json_path = os.path.join(sample_dir, "output.json")
        with open(json_path, "w") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        tqdm.write(f"  {sample_id}: {len(result['chunks'])} words, text={result['text'][:80]}...")

    print(f"转录完成，共 {len(to_process)} 个样本")


if __name__ == "__main__":
    main()
