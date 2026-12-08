#!/usr/bin/env python3
"""Recompute the displayed paper results from the released per-input labels."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


BENCH = Path(__file__).resolve().parents[1]
OPERATIONS = ("elaborate", "next", "confirm")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(rows):
    return {
        "inputs": len(rows),
        "effective": sum(row["effective"] for row in rows),
        "correct": sum(row["correct"] for row in rows),
    }


def quantile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def grouped_gain(baseline, pace, manifest):
    before = {row["sample_id"]: row for row in baseline}
    after = {row["sample_id"]: row for row in pace}
    if before.keys() != after.keys():
        raise ValueError("GCM conditions must contain the same paired sample IDs")
    shared = [sample for sample in sorted(before) if before[sample]["effective"] and after[sample]["effective"]]
    by_scenario = defaultdict(list)
    for sample in shared:
        by_scenario[manifest[sample]["scenario_id"]].append(
            int(after[sample]["correct"]) - int(before[sample]["correct"])
        )
    if not shared:
        return {"paired": 0, "gain_pp": None, "ci95_pp": None}

    blocks = [(sum(group), len(group)) for group in by_scenario.values()]
    result = {"paired": len(shared), "gain_pp": round(100 * sum(n for n, _ in blocks) / len(shared), 2)}
    rng = random.Random(13206)
    distribution = []
    for _ in range(10000):
        draw = rng.choices(blocks, k=len(blocks))
        distribution.append(100 * sum(n for n, _ in draw) / sum(d for _, d in draw))
    distribution.sort()
    result["ci95_pp"] = [round(distribution[i], 2) for i in (250, 9749)]
    return result


def summarize_gcm(evaluations, manifest):
    output = {}
    for panel, conditions in evaluations.items():
        ids = [set(row["sample_id"] for row in group) for group in conditions.values()]
        if not ids or any(group != ids[0] or not group.issubset(manifest) for group in ids):
            raise ValueError(f"Unmatched samples in {panel}")
        if any(len(rows) != len(ids[0]) for rows in conditions.values()):
            raise ValueError(f"Duplicate samples in {panel}")
        output[panel] = {}
        for condition, rows in conditions.items():
            output[panel][condition] = ratio(rows)
            if panel == "main":
                output[panel][condition]["by_operation"] = {
                    name: ratio([row for row in rows if manifest[row["sample_id"]]["interrupt_type"] == name])
                    for name in OPERATIONS
                }
        if panel == "main":
            output[panel]["paired"] = grouped_gain(conditions["baseline"], conditions["pace"], manifest)
        if panel == "component":
            output[panel]["recent_vs_shifted"] = grouped_gain(
                conditions["shifted_p1"], conditions["p1_5"], manifest
            )
    return output


def summarize_human(rows):
    arms = ("baseline", "pace")
    sample_ids = [{row["sample_id"] for row in rows if row["condition"] == arm} for arm in arms]
    if len(rows) != 96 or len(sample_ids[0]) != 48 or sample_ids[0] != sample_ids[1]:
        raise ValueError("Expected 48 distinct human evaluation pairs")

    reviewers = ("r1", "r2")
    if any("r3" in row or "r4" in row for row in rows):
        reviewers += ("r3", "r4")
    evaluators = ("automatic", *reviewers)
    if any(type(row.get(evaluator)) is not bool for row in rows for evaluator in evaluators):
        raise ValueError("Expected a boolean label for each evaluator on every recording")

    result = {
        reviewer: {
            **{arm: sum(row[reviewer] for row in rows if row["condition"] == arm) for arm in arms},
            **({"agreement_with_automatic": sum(row[reviewer] == row["automatic"] for row in rows)}
               if reviewer != "automatic" else {}),
        }
        for reviewer in evaluators
    }
    n = len(rows)
    if len(reviewers) == 2:
        same = sum(row["r1"] == row["r2"] for row in rows)
        r1 = Counter(row["r1"] for row in rows)
        r2 = Counter(row["r2"] for row in rows)
        chance = sum(r1[k] * r2[k] for k in r1) / n**2
        result.update(agreement=same, recordings=n, kappa=round((same / n - chance) / (1 - chance), 3)
                      if chance < 1 else None)
        return result

    votes = [sum(row[reviewer] for reviewer in reviewers) for row in rows]
    unanimous = sum(count in (0, 4) for count in votes)
    observed = sum(count * (count - 1) + (4 - count) * (3 - count) for count in votes) / (12 * n)
    success_rate = sum(votes) / (4 * n)
    chance = success_rate**2 + (1 - success_rate)**2
    result.update(
        agreement=unanimous, recordings=n, kappa_method="fleiss",
        kappa=round((observed - chance) / (1 - chance), 3) if chance < 1 else None,
    )

    majority = {arm: {} for arm in arms}
    auto_agreement = 0
    for row, count in zip(rows, votes):
        if count == 2:
            continue
        success = count >= 3
        majority[row["condition"]][row["sample_id"]] = success
        auto_agreement += success == row["automatic"]
    resolved = sum(len(items) for items in majority.values())
    paired = majority["baseline"].keys() & majority["pace"].keys()
    baseline = sum(majority["baseline"][sample] for sample in paired)
    pace = sum(majority["pace"][sample] for sample in paired)
    result["majority"] = {
        "recordings": resolved, "ties": n - resolved, "agreement_with_automatic": auto_agreement,
        "paired": {"pairs": len(paired), "baseline": baseline, "pace": pace,
                   "gain_pp": round(100 * (pace - baseline) / len(paired), 2) if paired else None},
    }
    return result


def paired_interval(values):
    if not values:
        return {"pairs": 0, "difference": None, "ci95": None}
    rng = random.Random(20261208)
    distribution = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return {"pairs": len(values), "difference": mean(values),
            "ci95": [quantile(distribution, q) for q in (.025, .975)]}


def summarize_fdb(rows):
    columns = {}
    for condition in ("baseline", "pace"):
        group = {row["case"]: row for row in rows if row["condition"] == condition}
        if group.keys() != set(range(1, 201)):
            raise ValueError(f"Incomplete FDB v1 condition: {condition}")
        columns[condition] = group
    if len(rows) != 400:
        raise ValueError("FDB v1 includes duplicate or unrecognized rows")

    output = {}
    for condition, group in columns.items():
        valid = [r for r in group.values() if r["effective"]]
        latency = sorted(r["first_word_ms"] for r in valid)
        output[condition] = {
            "total": len(group),
            "effective": len(valid),
            "quality_mean": mean(r["quality"] for r in valid) if valid else None,
            "first_word_mean_ms": mean(latency) if latency else None,
            "first_word_p90_ms": quantile(latency, .90) if latency else None,
        }

    paired = [(columns["baseline"][i], columns["pace"][i]) for i in range(1, 201)]
    valid_pairs = [(a, b) for a, b in paired if a["effective"] and b["effective"]]
    output["paired_quality"] = paired_interval([b["quality"] - a["quality"] for a, b in valid_pairs])
    output["paired_first_word_ms"] = paired_interval(
        [b["first_word_ms"] - a["first_word_ms"] for a, b in valid_pairs]
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcm-run-dir", type=Path, help="Summarize a fresh run_gcm.py output directory instead")
    args = parser.parse_args()
    manifest = {row["sample_id"]: row for row in read(BENCH / "data" / "samples.json")}
    table_data = BENCH / "paper_results"
    gcm = read(table_data / "gcm.json")
    if args.gcm_run_dir:
        fresh = {}
        for panel, conditions in gcm.items():
            directory = args.gcm_run_dir / panel
            if not directory.is_dir():
                continue
            fresh[panel] = {}
            for condition, expected in conditions.items():
                paths = sorted((directory / condition / "raa").glob("*/raa_rating.json"))
                rows = [read(path) for path in paths]
                if {row["sample_id"] for row in rows} != {row["sample_id"] for row in expected}:
                    parser.error(f"Incomplete full-panel results: {panel}/{condition}")
                fresh[panel][condition] = rows
        if not fresh:
            parser.error("No complete full-panel runs found")
        result = {"gcm": summarize_gcm(fresh, manifest)}
    else:
        result = {
            "gcm": summarize_gcm(gcm, manifest),
            "human": summarize_human(read(table_data / "human.json")),
            "fdb_v1": summarize_fdb(read(table_data / "fdb_v1.json")),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
