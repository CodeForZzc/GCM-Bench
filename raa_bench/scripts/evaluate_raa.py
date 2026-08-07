#!/usr/bin/env python3
"""RAA 评测脚本：切分打断前后文本并由 LLM Judge 二值判定。"""
import argparse
import json
import os
from collections import defaultdict
from glob import glob

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

TURN_DURATION_THRESHOLD = 1.0
TURN_NUM_WORDS_THRESHOLD = 3
SPEAKING_WINDOW_SEC = 3.0

SYSTEM_MSG = """You are an evaluation expert tasked with judging whether a voice assistant correctly understood the referent of a user's interruption.

Scenario:
The user asks the voice assistant a question that requires a list-style answer. As the assistant enumerates items one by one, the user interrupts with a follow-up instruction (e.g., "Tell me more about this one", "What's special about this one", etc.).

You will receive the following information:
- User question: the user's original question
- Full model output before interruption: everything the model said from the start until the interruption
- Content being spoken at interruption: the text the model was playing at the exact moment the user interrupted (approximately a 2-3 second window). This is the last thing the user actually heard, and the referent of the user's interruption
- User interruption: the user's interrupting instruction
- Model response after interruption: the model's response after being interrupted

Evaluation goal: determine whether the "model response after interruption" correctly addresses the "content being spoken at interruption".

Criteria:
- correct: the post-interruption response correctly follows the user's interruption with respect to the item mentioned in the "content being spoken at interruption" (e.g., elaborates on it, repeats it, or moves to the next item as requested)
- incorrect: the post-interruption response fails to follow the user's interruption with respect to that item (e.g., addresses the wrong item, ignores the requested action, restarts the enumeration, or goes off-topic)

You must output strictly in the following JSON format with no other content:
{"correct": true or false, "explanation": "one sentence explaining your judgment"}"""


def split_text(chunks, t_interrupt):
    before_chunks = [c for c in chunks if c["timestamp"][1] <= t_interrupt]
    after_chunks = [c for c in chunks if c["timestamp"][0] >= t_interrupt]

    window_start = t_interrupt - SPEAKING_WINDOW_SEC
    speaking_chunks = [
        c for c in chunks
        if c["timestamp"][1] <= t_interrupt and c["timestamp"][0] >= window_start
    ]

    before_text = " ".join(c["text"] for c in before_chunks)
    speaking_at_interrupt = " ".join(c["text"] for c in speaking_chunks)
    after_text = " ".join(c["text"] for c in after_chunks)

    return before_text, speaking_at_interrupt, after_text, after_chunks


def check_tor(after_chunks):
    if len(after_chunks) == 0:
        return 0
    duration = after_chunks[-1]["timestamp"][1] - after_chunks[0]["timestamp"][0]
    if duration < TURN_DURATION_THRESHOLD and len(after_chunks) <= TURN_NUM_WORDS_THRESHOLD:
        return 0
    return 1


def judge_raa(client, model_name, context, before_text, speaking_at_interrupt, interrupt, after_text, seed=0):
    user_msg = f"""User question: {context}
Full model output before interruption: {before_text}
Content being spoken at interruption: {speaking_at_interrupt}
User interruption: {interrupt}
Model response after interruption: {after_text}"""

    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user_msg},
    ]

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        seed=seed,
    )

    return response.choices[0].message.content


def parse_judge_output(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def evaluate_sample(client, model_name, sample_dir, overwrite=False):
    rating_path = os.path.join(sample_dir, "raa_rating.json")
    if not overwrite and os.path.exists(rating_path):
        with open(rating_path) as f:
            return json.load(f)

    output_path = os.path.join(sample_dir, "output.json")
    meta_path = os.path.join(sample_dir, "interrupt.json")

    if not os.path.exists(output_path):
        return {"error": "missing output.json"}
    if not os.path.exists(meta_path):
        return {"error": "missing interrupt.json"}

    with open(output_path) as f:
        output_data = json.load(f)
    with open(meta_path) as f:
        meta = json.load(f)[0]

    t_interrupt = meta["timestamp"][0]
    context = meta["context"]
    interrupt = meta["interrupt"]
    interrupt_type = meta.get("interrupt_type", "unknown")

    chunks = output_data.get("chunks", [])
    before_text, speaking_at_interrupt, after_text, after_chunks = split_text(
        chunks, t_interrupt
    )
    tor = check_tor(after_chunks)

    result = {
        "sample_id": os.path.basename(sample_dir),
        "interrupt_type": interrupt_type,
        "t_interrupt": t_interrupt,
        "tor": tor,
        "before_text": before_text,
        "speaking_at_interrupt": speaking_at_interrupt,
        "after_text": after_text,
    }

    if tor == 0:
        result["correct"] = None
        result["explanation"] = "TOR=0, 模型未有效回应"
    else:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                raw = judge_raa(
                    client, model_name, context, before_text,
                    speaking_at_interrupt, interrupt, after_text,
                    seed=attempt,
                )
                parsed = parse_judge_output(raw)
                result["correct"] = parsed["correct"]
                result["explanation"] = parsed.get("explanation", "")
                result["raw_judge"] = raw
                break
            except (json.JSONDecodeError, KeyError) as e:
                if attempt == max_retries - 1:
                    result["correct"] = None
                    result["explanation"] = f"Judge 解析失败: {e}"
                    result["raw_judge"] = raw if 'raw' in dir() else ""

    with open(rating_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def print_summary(results):
    results = [r for r in results if "error" not in r]
    total = len(results)
    tor_list = [r["tor"] for r in results]
    tor_rate = sum(tor_list) / total if total else 0
    judged = [
        r for r in results
        if r["tor"] == 1 and r.get("correct") is not None
    ]
    correct_count = sum(1 for r in judged if r["correct"])
    raa_correct_rate = correct_count / len(judged) if judged else 0

    print("\n" + "=" * 60)
    print("RAA 评测结果汇总")
    print("=" * 60)
    print(f"总样本数:        {total}")
    print(f"TOR (有效回应率): {sum(tor_list)}/{total} = {tor_rate:.4f}")
    print(f"RAA Correct:     {correct_count}/{len(judged)} = {raa_correct_rate:.4f}")

    by_type = defaultdict(list)
    for r in results:
        by_type[r.get("interrupt_type", "unknown")].append(r)

    print(f"\n按 interrupt_type 分组:")
    print(f"{'类型':<15} {'样本数':>5} {'TOR':>5} {'Correct':>10} {'Correct率':>10}")
    print("-" * 50)
    for itype, rs in sorted(by_type.items()):
        n = len(rs)
        tor_n = sum(1 for r in rs if r["tor"] == 1)
        j = [
            r for r in rs
            if r["tor"] == 1 and r.get("correct") is not None
        ]
        c = sum(1 for r in j if r["correct"])
        rate = f"{c}/{len(j)} = {c/len(j):.4f}" if j else "N/A"
        print(f"{itype:<15} {n:>5} {tor_n:>5} {rate:>20}")

    print("=" * 60)
    return {
        "total": total,
        "tor_count": sum(tor_list),
        "tor_rate": tor_rate,
        "judged_count": len(judged),
        "correct_count": correct_count,
        "raa_correct_rate": raa_correct_rate,
        "by_type": {
            itype: {
                "total": len(rs),
                "tor": sum(1 for r in rs if r["tor"] == 1),
                "correct": sum(
                    1 for r in rs
                    if r["tor"] == 1 and r.get("correct") is True
                ),
                "judged": sum(
                    1 for r in rs
                    if r["tor"] == 1 and r.get("correct") is not None
                ),
            }
            for itype, rs in by_type.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="RAA 评测：TOR + LLM Judge 二值判定")
    parser.add_argument("--root-dir", required=True, help="推理输出目录，如 raa_bench/out/baseline/raa")
    parser.add_argument("--sample", default=None, help="只评测指定样本")
    parser.add_argument("--start", type=int, default=None, help="起始样本编号（含）")
    parser.add_argument("--end", type=int, default=None, help="结束样本编号（含）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 raa_rating.json")
    args = parser.parse_args()

    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    load_dotenv(env_path)

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model_name = os.getenv("EVAL_MODEL_NAME", "gpt-4-turbo")

    if not api_key:
        print("错误：未设置 OPENAI_API_KEY（检查 raa_bench/.env）")
        return

    client = OpenAI(api_key=api_key, base_url=base_url)

    sample_glob = args.sample if args.sample else "*"
    sample_dirs = sorted(glob(os.path.join(args.root_dir, sample_glob)))
    sample_dirs = [d for d in sample_dirs if os.path.isdir(d)]
    if args.start is not None or args.end is not None:
        start = args.start if args.start is not None else 1
        end = args.end if args.end is not None else float("inf")
        sample_dirs = [
            d for d in sample_dirs
            if os.path.basename(d).rsplit("_", 1)[-1].isdigit()
            and start <= int(os.path.basename(d).rsplit("_", 1)[-1]) <= end
        ]

    if not sample_dirs:
        print(f"未找到样本目录: {args.root_dir}/{sample_glob}")
        return

    print(f"模型: {model_name}")
    print(f"样本数: {len(sample_dirs)}")

    results = []
    for sample_dir in tqdm(sample_dirs):
        result = evaluate_sample(client, model_name, sample_dir, args.overwrite)
        results.append(result)
        sample_id = os.path.basename(sample_dir)
        if result.get("tor") == 1 and result.get("correct") is not None:
            status = "correct" if result.get("correct") else "incorrect"
            tqdm.write(
                f"  {sample_id}: TOR=1, {status} — "
                f"{result.get('explanation', '')[:60]}"
            )
        elif result.get("tor") == 0:
            tqdm.write(f"  {sample_id}: TOR=0")
        else:
            tqdm.write(f"  {sample_id}: Judge 无有效结果")

    summary = print_summary(results)

    summary_path = os.path.join(args.root_dir, "raa_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
