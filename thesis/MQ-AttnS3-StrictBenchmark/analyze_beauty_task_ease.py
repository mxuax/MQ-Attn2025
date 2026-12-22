"""Task-ease diagnostics on the four main-table files.

No new training. Leave-one-out: train prefix s[:-2], test history s[:-1],
test target s[-1]. Popularity and Markov counts use only training prefixes.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "diagnostics" / "beauty_task_ease.json"

DATASETS = [
    {
        "name": "LastFM",
        "seq": ROOT.parent / "MQ-AttnS3" / "data" / "LastFM.txt",
        "s3_h10": 0.0716,
        "sas_h10": 0.0661,
        "n_items": 3646,
        "both_hit_s3": 47 / 1090,
        "both_miss_s3": 952 / 1090,
    },
    {
        "name": "Sports Long-20",
        "seq": ROOT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core.txt",
        "s3_h10": 0.0374,
        "sas_h10": 0.0441,
        "n_items": 5968,
        "both_hit_s3": 14 / 908,
        "both_miss_s3": 837 / 908,
    },
    {
        "name": "Beauty Long-20",
        "seq": ROOT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core.txt",
        "s3_h10": 0.2372,
        "sas_h10": 0.2268,
        "n_items": 4411,
        "both_hit_s3": 180 / 957,
        "both_miss_s3": 682 / 957,
    },
    {
        "name": "Toys Long-10",
        "seq": ROOT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core.txt",
        "s3_h10": 0.0925,
        "sas_h10": 0.0801,
        "n_items": 9959,
        "both_hit_s3": 251 / 3957,
        "both_miss_s3": 3473 / 3957,
    },
]


def load_sequences(path: Path) -> list[list[int]]:
    seqs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            seqs.append([int(x) for x in parts[1:]])
    return seqs


def gini(counts: np.ndarray) -> float:
    x = np.sort(counts.astype(np.float64))
    if x.sum() <= 0:
        return float("nan")
    n = x.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * x.sum())) - (n + 1.0) / n)


def rank_masked(score: np.ndarray, hist: set[int], tgt: int) -> int:
    """0-based rank: how many unmasked items score strictly above the target."""
    tgt_s = float(score[tgt])
    better = 0
    for i, s in enumerate(score):
        if i == 0 or i in hist or i == tgt:
            continue
        if s > tgt_s:
            better += 1
        elif s == tgt_s and i < tgt:
            better += 1
    return better


def analyse(spec: dict) -> dict:
    seqs = load_sequences(spec["seq"])
    n_items = spec["n_items"]
    train_item = np.zeros(n_items + 1, dtype=np.int32)
    trans = defaultdict(Counter)
    test_targets = []
    test_hists = []
    last_items = []
    for seq in seqs:
        train = seq[:-2]
        hist = seq[:-1]
        tgt = seq[-1]
        for it in train:
            train_item[it] += 1
        for a, b in zip(train, train[1:]):
            trans[a][b] += 1
        test_targets.append(tgt)
        test_hists.append(set(hist))
        last_items.append(hist[-1])

    n_users = len(seqs)
    pops = train_item[1:].astype(np.float64)
    tot = float(pops.sum())
    item_entropy = 0.0
    if tot > 0:
        p = pops[pops > 0] / tot
        item_entropy = float(-(p * np.log2(p)).sum())

    cutoff_pop = float(np.quantile(pops, 0.90))
    pop_ranks = []
    markov_ranks = []
    pop_in_top10pct = 0
    pop_score = train_item.astype(np.float64)
    for tgt, hist, last in zip(test_targets, test_hists, last_items):
        pop_ranks.append(rank_masked(pop_score, hist, tgt))
        if train_item[tgt] >= cutoff_pop:
            pop_in_top10pct += 1
        mc_score = np.zeros(n_items + 1, dtype=np.float64)
        for item, c in trans[last].items():
            if item <= n_items:
                mc_score[item] = float(c)
        # tie-break Markov by popularity, then id
        mc_score = mc_score * (n_items + 2) + pop_score + np.arange(n_items + 1)[::-1] / (n_items + 2)
        markov_ranks.append(rank_masked(mc_score, hist, tgt))

    tgt_pops = train_item[np.array(test_targets)].astype(np.float64)
    pop_h10 = float(np.mean([r < 10 for r in pop_ranks]))
    pop_h20 = float(np.mean([r < 20 for r in pop_ranks]))
    mk_h10 = float(np.mean([r < 10 for r in markov_ranks]))
    mk_h20 = float(np.mean([r < 20 for r in markov_ranks]))
    return {
        "n_users": n_users,
        "n_items": n_items,
        "actions_per_item": tot / max(n_items, 1),
        "item_freq_gini": gini(pops),
        "item_entropy_bits": item_entropy,
        "target_train_pop_median": float(np.median(tgt_pops)),
        "target_train_pop_mean": float(tgt_pops.mean()),
        "pct_target_in_top10pct_items": pop_in_top10pct / n_users,
        "popularity_HIT@10": pop_h10,
        "popularity_HIT@20": pop_h20,
        "markov1_HIT@10": mk_h10,
        "markov1_HIT@20": mk_h20,
        "s3rec_HIT@10": spec["s3_h10"],
        "sasrec_HIT@10": spec["sas_h10"],
        "s3_both_hit": spec["both_hit_s3"],
        "s3_both_miss": spec["both_miss_s3"],
        "sas_minus_s3_HIT@10": spec["sas_h10"] - spec["s3_h10"],
        "sas_over_pop_HIT@10": spec["sas_h10"] - pop_h10,
    }


def main() -> None:
    rows = {}
    for spec in DATASETS:
        print(f"analysing {spec['name']} ...", flush=True)
        rows[spec["name"]] = analyse(spec)
        print(json.dumps({spec["name"]: rows[spec["name"]]}, indent=2), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
