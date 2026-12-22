"""Quantify how often the leave-one-out test target already appears in history."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent

DATASETS = {
    "LastFM": WORKSPACE / "MQ-AttnS3" / "data" / "LastFM.txt",
    "Amazon-Sports-Long-20-2core": ROOT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core.txt",
    "Amazon-Beauty-Long-20-2core": ROOT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core.txt",
    "Amazon-Toys-Long-10-2core": ROOT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core.txt",
    "Yelp-Long-20": ROOT / "data" / "yelp_long_20" / "Yelp-Long-20.txt",
    "Yelp-Long-20-3core": ROOT / "data" / "yelp_long_20_3core" / "Yelp-Long-20-3core.txt",
    "Yelp-Long-20-Prefix3Core": ROOT / "data" / "yelp_long_20_prefix3core" / "Yelp-Long-20-Prefix3Core.txt",
    "ml-1m": WORKSPACE / "MQ-AttnSAS-StrictBenchmark" / "data" / "sequences" / "ml-1m.txt",
}

YELP_JSONL = {
    "Yelp-Long-20 S3 q1 h64": ROOT / "output" / "diagnostics_s3scale_h64_continue300to700" / "strict_matched_v1" / "Yelp-Long-20" / "q1-h64-seed42" / "test_full_sort_per_user.jsonl",
    "Yelp-Long-20 SASRec h128": WORKSPACE / "MQ-AttnSAS-StrictBenchmark" / "output" / "strict_matched_v1" / "Yelp-Long-20" / "sasrec-h128-seed42" / "test_full_sort_per_user.jsonl",
    "Yelp-Long-20-3core S3 q1 h64": ROOT / "output" / "diagnostics_yelp_long20_3core_h64_ft100" / "strict_matched_v1" / "Yelp-Long-20-3core" / "q1-h64-seed42" / "test_full_sort_per_user.jsonl",
}


def load_sequences(path: Path) -> list[list[int]]:
    sequences = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        sequences.append([int(x) for x in parts[1:]])
    return sequences


def summarise(name: str, sequences: list[list[int]]) -> dict:
    n = len(sequences)
    any_repeat = test_in_hist = valid_in_hist = 0
    test_hit_if_masked = 0
    for seq in sequences:
        if len(seq) < 3:
            continue
        if len(seq) != len(set(seq)):
            any_repeat += 1
        if seq[-1] in seq[:-1]:
            test_in_hist += 1
        if seq[-2] in seq[:-2]:
            valid_in_hist += 1
    return {
        "dataset": name,
        "n_users": n,
        "any_repeat_user": any_repeat,
        "any_repeat_rate": any_repeat / n if n else 0.0,
        "test_target_in_history": test_in_hist,
        "test_target_in_history_rate": test_in_hist / n if n else 0.0,
        "valid_target_in_history": valid_in_hist,
        "valid_target_in_history_rate": valid_in_hist / n if n else 0.0,
        "implied_fullsort_hit_ceiling_if_mask_all": 1.0 - test_in_hist / n if n else 0.0,
    }


def jsonl_repeat_metrics(jsonl: Path, sequences: list[list[int]]) -> dict:
    records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    repeat_users, unique_users = [], []
    for rec in records:
        seq = sequences[rec["user_id"]]
        bucket = repeat_users if seq[-1] in seq[:-1] else unique_users
        bucket.append(rec)
    def agg(rows):
        if not rows:
            return {"n": 0, "hit@10": None, "ndcg@10": None, "n_nonfinite_target_score": 0}
        scores = [r.get("target_score") for r in rows]
        nonfinite = sum(1 for s in scores if s is None or s != s or s == float("-inf") or s == float("inf"))
        return {
            "n": len(rows),
            "hit@10": sum(r["hit@10"] for r in rows) / len(rows),
            "ndcg@10": sum(r["ndcg@10"] for r in rows) / len(rows),
            "n_nonfinite_target_score": nonfinite,
            "n_hit10_zero": sum(1 for r in rows if r["hit@10"] == 0),
        }
    return {"repeat_target": agg(repeat_users), "new_target": agg(unique_users)}


def main():
    rows = []
    for name, path in DATASETS.items():
        if not path.exists():
            rows.append({"dataset": name, "missing": str(path)})
            continue
        rows.append(summarise(name, load_sequences(path)))
    yelp_eval = {}
    for label, jsonl in YELP_JSONL.items():
        data_key = "Yelp-Long-20-3core" if "3core" in label else "Yelp-Long-20"
        seq_path = DATASETS[data_key]
        if jsonl.exists() and seq_path.exists():
            yelp_eval[label] = jsonl_repeat_metrics(jsonl, load_sequences(seq_path))
        else:
            yelp_eval[label] = {"missing": str(jsonl)}
    payload = {"datasets": rows, "existing_yelp_fullsort_split": yelp_eval}
    out = ROOT / "output" / "diagnostics" / "repeat_target_mask_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
