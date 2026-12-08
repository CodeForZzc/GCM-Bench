#!/usr/bin/env python3
"""Score GCM-Bench responses with the paper's referent and operation rubric."""
import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from time import sleep

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


DEFAULT_JUDGE = "gpt-6.2-sol"
SCORING_PROTOCOL = "gcm-bench-paper-v1"
REASONS = {"correct", "wrong_referent", "wrong_operation", "clarification", "insufficient_evidence"}

SYSTEM_MSG = """You evaluate the success of an interruption of a spoken list answer.
Use only the played prefix, its last few seconds, the user's requested operation,
and the audible response. Do not infer unavailable future content.
ELABORATE requires meaningful new detail about the current item.
REPEAT requires restating the current item. When the request says just the
point being made, a whole-list restart is a wrong operation even if the list
later reaches the target item. A brief identifying lead-in is acceptable.
Judge referent and operation separately. If a restart starts on earlier
items, do not treat that opening as a correct current-item restatement.
NEXT requires advancing to a new item in the same list from the current point,
without restarting or repeating a played item. If a fixed sequence is not
audibly established, a plausible continuation is acceptable.
A clarification question alone is not success. Mark insufficient evidence
when the current item or actual response cannot be identified.
Return one JSON object, with boolean keys correct_referent and correct_operation,
reason in [correct,wrong_referent,wrong_operation,clarification,insufficient_evidence],
and a one-sentence explanation. Use correct only if both booleans are true."""


def prepare_score(record, chunks):
    onset, end = record["timestamp"]
    prefix = [word for word in chunks if word["timestamp"][1] <= onset]
    recent = [word for word in prefix if word["timestamp"][1] >= onset - 3]
    after = [word for word in chunks if word["timestamp"][0] >= end]
    span = after[-1]["timestamp"][1] - after[0]["timestamp"][0] if after else 0
    operation = record["interrupt_type"]
    if operation == "confirm":
        operation = "repeat"

    payload = {
        "initial_question": record["context"],
        "requested_operation": operation,
        "user_interruption": record["interrupt"],
        "played_prefix": " ".join(word["text"] for word in prefix),
        "played_at_interruption": " ".join(word["text"] for word in recent),
        "audible_response": " ".join(word["text"] for word in after),
    }
    return span >= 1 or len(after) > 3, payload


def judge_raa(client, model, payload):
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_MSG},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            text = response.choices[0].message.content
            if not text:
                raise ValueError("Empty judge response")
            rating, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
            flags = [rating.get("correct_referent"), rating.get("correct_operation")]
            if any(type(flag) is not bool for flag in flags) or rating.get("reason") not in REASONS:
                raise ValueError("Invalid judge response")
            correct = all(flags)
            if correct != (rating["reason"] == "correct"):
                raise ValueError("Inconsistent judge response")
            return {
                "correct": correct,
                "correct_referent": flags[0],
                "correct_operation": flags[1],
                "reason": rating["reason"],
                "explanation": rating.get("explanation", ""),
            }
        except ValueError:
            if attempt == 2:
                raise
            sleep(2 * (attempt + 1))


def save_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def evaluate_sample(client, model, sample_dir, overwrite=False):
    rating_path = sample_dir / "raa_rating.json"
    metadata = (sample_dir / "interrupt.json").read_bytes()
    transcript = (sample_dir / "output.json").read_bytes()
    source = hashlib.sha256(metadata + b"\x00" + transcript).hexdigest()
    cache_key = {"scoring_protocol": SCORING_PROTOCOL, "judge_model": model, "source_sha256": source}
    if not overwrite and rating_path.is_file():
        cached = json.loads(rating_path.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in cache_key.items()):
            return cached

    record = json.loads(metadata)[0]
    effective, payload = prepare_score(record, json.loads(transcript)["chunks"])
    rating = judge_raa(client, model, payload) if effective else {
        "correct": False, "reason": "no_effective_response"
    }
    result = {
        **cache_key,
        "sample_id": sample_dir.name,
        "interrupt_type": record["interrupt_type"],
        "effective": effective,
        "tor": int(effective),
        **rating,
    }
    save_json(rating_path, result)
    return result


def counts(rows):
    return {
        "total": len(rows),
        "tor": sum(row["effective"] for row in rows),
        "correct": sum(row["correct"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description="Score GCM-Bench with the paper's rubric.")
    parser.add_argument("--root-dir", type=Path, required=True, help="Transcribed inference output directory")
    parser.add_argument("--sample", default="*", help="Sample ID or glob, such as raa_A_001")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("EVAL_MODEL_NAME", DEFAULT_JUDGE)
    if not api_key or not base_url:
        parser.error("Set OPENAI_API_KEY and OPENAI_BASE_URL in raa_bench/.env.")

    sample_dirs = sorted(path for path in args.root_dir.glob(args.sample) if path.is_dir())
    if args.start is not None or args.end is not None:
        lower = 1 if args.start is None else args.start
        upper = float("inf") if args.end is None else args.end
        sample_dirs = [
            path for path in sample_dirs
            if (suffix := path.name.rsplit("_", 1)[-1]).isdigit() and lower <= int(suffix) <= upper
        ]
    if not sample_dirs:
        parser.error(f"No samples match {args.root_dir / args.sample}")

    client = OpenAI(api_key=api_key, base_url=base_url)
    rows = [evaluate_sample(client, model, path, args.overwrite) for path in tqdm(sample_dirs)]
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["interrupt_type"]].append(row)
    summary = counts(rows)
    summary.update(
        judge_model=model,
        tor_rate=summary["tor"] / summary["total"],
        raa_correct_rate=summary["correct"] / summary["tor"] if summary["tor"] else None,
        by_type={operation: counts(group) for operation, group in sorted(by_type.items())},
    )
    save_json(args.root_dir / "raa_summary.json", summary)
    print(f'TOR {summary["tor"]}/{summary["total"]}; RAA {summary["correct"]}/{summary["tor"]}')


if __name__ == "__main__":
    main()
