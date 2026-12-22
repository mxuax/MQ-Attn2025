"""Stratify matched q-window accuracy differences by user-history mechanisms."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from strict_data import load_strict_splits


def load_records(path: Path) -> dict[int, dict]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        user_id = record["user_id"]
        if user_id in records:
            raise ValueError(f"Duplicate user {user_id} in {path}.")
        records[user_id] = record
    return records


def jaccard(left: list[int], right: list[int]) -> float:
    union = set(left) | set(right)
    return len(set(left) & set(right)) / len(union) if union else 0.0


def bin_repeat_rate(value: float) -> str:
    if value == 0:
        return "zero"
    if value <= 0.10:
        return "(0,0.10]"
    if value <= 0.25:
        return "(0.10,0.25]"
    return ">0.25"


def bin_frequency(value: int) -> str:
    if value <= 3:
        return "<=3"
    if value <= 5:
        return "4-5"
    if value <= 10:
        return "6-10"
    return ">10"


def bin_attributes(value: int) -> str:
    if value <= 2:
        return "0-2"
    if value <= 5:
        return "3-5"
    return "6+"


def quantile_bins(values: dict[int, float]) -> dict[int, str]:
    if not values:
        return {}
    low, high = np.quantile(list(values.values()), [1 / 3, 2 / 3])
    result = {}
    for user_id, value in values.items():
        result[user_id] = "low" if value <= low else "medium" if value <= high else "high"
    return result


def summarize(records: list[dict]) -> dict:
    if not records:
        return {"users": 0}
    metrics = ("hit@1", "hit@5", "hit@10", "ndcg@5", "ndcg@10", "ndcg@20")
    result = {"users": len(records)}
    for metric in metrics:
        q1 = np.array([record["q1"][metric] for record in records], dtype=float)
        windowed = np.array([record["windowed"][metric] for record in records], dtype=float)
        result[metric] = {
            "q1_mean": float(q1.mean()),
            "windowed_mean": float(windowed.mean()),
            "windowed_minus_q1": float((windowed - q1).mean()),
        }
    return result


def stratify(records: list[dict], key: str) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record[key]].append(record)
    return {group: summarize(group_records) for group, group_records in sorted(grouped.items())}


def main():
    parser = argparse.ArgumentParser(
        description="Analyse matched q1/windowed per-user accuracy differences without retraining."
    )
    parser.add_argument("--data_file", type=Path, required=True)
    parser.add_argument("--attributes_file", type=Path, required=True)
    parser.add_argument("--q1_records", type=Path, required=True)
    parser.add_argument("--windowed_records", type=Path, required=True)
    parser.add_argument("--window_size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.window_size < 2:
        raise ValueError("--window_size must be at least two.")

    _, raw_sequences, train_sequences, _ = load_strict_splits(args.data_file)
    attributes = json.loads(args.attributes_file.read_text(encoding="utf-8"))
    q1_records = load_records(args.q1_records)
    windowed_records = load_records(args.windowed_records)
    if set(q1_records) != set(windowed_records):
        raise ValueError("q1 and windowed records must have identical test users.")

    train_frequency = Counter(item for sequence in train_sequences for item in sequence)
    coherence_values = {}
    prepared = []
    for user_id in sorted(q1_records):
        sequence = raw_sequences[user_id]
        history, target = sequence[:-1], sequence[-1]
        window = history[-args.window_size :]
        repeat_rate = 1.0 - len(set(history)) / len(history)
        pair_scores = [
            jaccard(
                attributes.get(str(left), []),
                attributes.get(str(right), []),
            )
            for left, right in zip(window, window[1:])
        ]
        coherence_values[user_id] = float(np.mean(pair_scores)) if pair_scores else 0.0
        prepared.append(
            {
                "user_id": user_id,
                "q1": q1_records[user_id],
                "windowed": windowed_records[user_id],
                "repeat_rate": repeat_rate,
                "repeat_group": bin_repeat_rate(repeat_rate),
                "window_unique_ratio": len(set(window)) / args.window_size,
                "target_train_frequency": train_frequency[target],
                "target_frequency_group": bin_frequency(train_frequency[target]),
                "target_attribute_count": len(attributes.get(str(target), [])),
                "target_attribute_group": bin_attributes(len(attributes.get(str(target), []))),
                "window_attribute_coherence": coherence_values[user_id],
            }
        )

    coherence_groups = quantile_bins(coherence_values)
    for record in prepared:
        record["coherence_tertile"] = coherence_groups[record["user_id"]]
        record["window_unique_ratio_group"] = f"{record['window_unique_ratio']:.3f}"

    report = {
        "protocol": "window_mechanism_stratification_v1",
        "window_size": args.window_size,
        "users": len(prepared),
        "overall": summarize(prepared),
        "strata": {
            "repeat_rate": stratify(prepared, "repeat_group"),
            "window_unique_ratio": stratify(prepared, "window_unique_ratio_group"),
            "target_train_frequency": stratify(prepared, "target_frequency_group"),
            "target_attribute_count": stratify(prepared, "target_attribute_group"),
            "window_attribute_coherence_tertile": stratify(prepared, "coherence_tertile"),
        },
        "per_user": [
            {
                key: value
                for key, value in record.items()
                if key not in {"q1", "windowed"}
            }
            | {
                "delta_hit@10": record["windowed"]["hit@10"] - record["q1"]["hit@10"],
                "delta_ndcg@10": record["windowed"]["ndcg@10"] - record["q1"]["ndcg@10"],
            }
            for record in prepared
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("protocol", "window_size", "users", "overall", "strata")}, indent=2))


if __name__ == "__main__":
    main()
