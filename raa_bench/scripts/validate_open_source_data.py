#!/usr/bin/env python3
"""离线检查拟公开 RAA 数据的文件与元数据完整性。"""

import argparse
import json
from pathlib import Path


REQUIRED_FIELDS = {
    "context",
    "interrupt",
    "timestamp",
    "interrupt_type",
    "scenario_id",
    "delay_seconds",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="校验 RAA 公开数据")
    parser.add_argument("--data-dir", default="raa_bench/data")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    samples = json.loads((data_dir / "samples.json").read_text())
    scenarios = json.loads((data_dir / "scenarios.json").read_text())
    sample_root = data_dir / "raa"

    if len(samples) != 108:
        raise ValueError(f"samples.json 应包含 108 条样本，实际为 {len(samples)}")
    scenario_ids = {item["id"] for item in scenarios}
    sample_scenario_ids = {item["scenario_id"] for item in samples}
    if len(sample_scenario_ids) != 12:
        raise ValueError(
            f"108 条样本应使用 12 个场景，实际为 {len(sample_scenario_ids)}"
        )
    if not sample_scenario_ids.issubset(scenario_ids):
        missing = sorted(sample_scenario_ids - scenario_ids)
        raise ValueError(f"samples.json 引用了未定义场景: {missing}")

    seen_ids = set()
    for sample in samples:
        sample_id = sample["sample_id"]
        if sample_id in seen_ids:
            raise ValueError(f"重复 sample_id: {sample_id}")
        seen_ids.add(sample_id)
        sample_dir = sample_root / sample_id
        wav_path = sample_dir / "input.wav"
        metadata_path = sample_dir / "interrupt.json"
        if not wav_path.is_file() or wav_path.stat().st_size == 0:
            raise FileNotFoundError(f"缺失或为空: {wav_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"缺失: {metadata_path}")

        metadata = json.loads(metadata_path.read_text())
        if len(metadata) != 1 or not REQUIRED_FIELDS.issubset(metadata[0]):
            raise ValueError(f"元数据字段不完整: {metadata_path}")
        start, end = metadata[0]["timestamp"]
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or start >= end:
            raise ValueError(f"无效 timestamp: {metadata_path}")

    print(
        "RAA public data valid: "
        f"{len(samples)} samples, {len(sample_scenario_ids)} selected scenarios "
        f"from {len(scenario_ids)} catalog scenarios"
    )


if __name__ == "__main__":
    main()
