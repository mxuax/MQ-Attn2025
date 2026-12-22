"""Prefix-length stratified full-sort HIT/NDCG from saved per-user JSONL."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SAS = ROOT.parent / "MQ-AttnSAS-StrictBenchmark"
OUT = ROOT / "output" / "diagnostics" / "prefix_length_stratified.json"

BINS = (
    ("1-19", 1, 19),
    ("20-29", 20, 29),
    ("30-39", 30, 39),
    ("40-49", 40, 49),
    ("ge50", 50, 10_000),
)

PAIRS = [
    {
        "family": "S3",
        "dataset": "LastFM",
        "baseline": ROOT / "output" / "strict_matched_v1" / "LastFM" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "q1",
        "miq": ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q5",
        "also": [
            ("q2", ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q2-h128-seed42" / "test_full_sort_per_user.jsonl"),
        ],
    },
    {
        "family": "S3",
        "dataset": "Sports Long-20",
        "baseline": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "q1",
        "miq": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "windowed_q3-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q3",
    },
    {
        "family": "S3",
        "dataset": "Beauty Long-20",
        "baseline": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "q1",
        "miq": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q5",
    },
    {
        "family": "S3",
        "dataset": "Toys Long-10",
        "baseline": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "q1",
        "miq": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "windowed_q3-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q3",
    },
    {
        "family": "SAS",
        "dataset": "LastFM",
        "baseline": SAS / "output" / "strict_matched_v1" / "LastFM" / "sasrec-h128-t200-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "SASRec",
        "miq": SAS / "output" / "strict_matched_v1" / "LastFM" / "sas_miq_q2-h128-t200-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q2",
    },
    {
        "family": "SAS",
        "dataset": "Sports Long-20",
        "baseline": SAS / "output" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "sasrec-h128-t200-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "SASRec",
        "miq": SAS / "output" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "sas_miq_q2-h128-t200-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q2",
    },
    {
        "family": "SAS",
        "dataset": "MovieLens-1M",
        "baseline": SAS / "output" / "strict_matched_v1" / "ml-1m" / "sasrec-h128-t200-seed42" / "test_full_sort_per_user.jsonl",
        "baseline_name": "SASRec",
        "miq": SAS / "output" / "strict_matched_v1" / "ml-1m" / "sas_miq_q7-h128-t200-seed42" / "test_full_sort_per_user.jsonl",
        "miq_name": "q7",
    },
]


def load_jsonl(path: Path) -> dict[int, dict]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records[rec["user_id"]] = rec
    return records


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "hit@10": None, "ndcg@10": None}
    return {
        "n": len(rows),
        "hit@10": float(np.mean([r["hit@10"] for r in rows])),
        "ndcg@10": float(np.mean([r["ndcg@10"] for r in rows])),
    }


def bin_name(length: int) -> str:
    for name, lo, hi in BINS:
        if lo <= length <= hi:
            return name
    return "other"


def compare(left: dict[int, dict], right: dict[int, dict]) -> dict:
    shared = sorted(set(left) & set(right))
    overall = {
        "n": len(shared),
        "baseline": metrics([left[i] for i in shared]),
        "miq": metrics([right[i] for i in shared]),
    }
    overall["delta_hit@10"] = overall["miq"]["hit@10"] - overall["baseline"]["hit@10"]
    overall["delta_ndcg@10"] = overall["miq"]["ndcg@10"] - overall["baseline"]["ndcg@10"]
    by_bin = {}
    for name, _, _ in BINS:
        ids = [i for i in shared if bin_name(left[i]["seq_length"]) == name]
        if not ids:
            by_bin[name] = {"n": 0}
            continue
        base = metrics([left[i] for i in ids])
        miq = metrics([right[i] for i in ids])
        by_bin[name] = {
            "n": len(ids),
            "baseline": base,
            "miq": miq,
            "delta_hit@10": miq["hit@10"] - base["hit@10"],
            "delta_ndcg@10": miq["ndcg@10"] - base["ndcg@10"],
        }
    return {"overall": overall, "by_bin": by_bin}


def main():
    payload = []
    for spec in PAIRS:
        if not spec["baseline"].exists() or not spec["miq"].exists():
            payload.append({**{k: spec[k] for k in ("family", "dataset")}, "missing": True})
            continue
        left, right = load_jsonl(spec["baseline"]), load_jsonl(spec["miq"])
        result = {
            "family": spec["family"],
            "dataset": spec["dataset"],
            "baseline_name": spec["baseline_name"],
            "miq_name": spec["miq_name"],
            **compare(left, right),
        }
        extras = {}
        for name, path in spec.get("also", []):
            if path.exists():
                extras[name] = compare(left, load_jsonl(path))
        if extras:
            result["also"] = extras
        payload.append(result)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
