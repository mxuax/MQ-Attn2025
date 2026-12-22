"""Dump SAS-family markdown tables with HIT/NDCG @1,5,10,20."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "output" / "strict_matched_v1"
MODELS = [
    ("SASRec", "sasrec-h128-seed42"),
    ("SAS+MIQ q2", "sas_miq_q2-h128-seed42"),
    ("SAS+MIQ q3", "sas_miq_q3-h128-seed42"),
    ("SAS+MIQ q5", "sas_miq_q5-h128-seed42"),
]
FULL_KEYS = ["hit@1", "hit@5", "hit@10", "hit@20", "ndcg@1", "ndcg@5", "ndcg@10", "ndcg@20", "mrr"]
SAMPLED_KEYS = ["hit@1", "hit@5", "hit@10", "hit@20", "ndcg@1", "ndcg@5", "ndcg@10", "ndcg@20", "mrr"]


def load(ds: str, arch: str) -> dict:
    r = json.loads((ROOT / ds / arch / "results.json").read_text(encoding="utf-8"))
    for split in ("full_sort", "sampled_99neg"):
        block = r[split]
        block["ndcg@1"] = block["hit@1"]
    return r


def fmt(x: float) -> str:
    return f"{x:.4f}"


def bold_table(rows: list[dict], keys: list[str], split: str) -> str:
    best = {}
    for key in keys:
        vals = [row[split][key] for row in rows]
        best[key] = max(vals)
    lines = []
    header = (
        "| Model | Best epoch | "
        + " | ".join(
            f"Full {k.upper().replace('HIT@', 'HIT@').replace('NDCG@', 'NDCG@').replace('MRR', 'MRR')}"
            if split == "full_sort"
            else f"Sampled {k.upper().replace('HIT@', 'HR@')}"
            for k in keys
        )
        + " |"
    )
    # Use explicit labels
    if split == "full_sort":
        labels = ["HIT@1", "HIT@5", "HIT@10", "HIT@20", "NDCG@1", "NDCG@5", "NDCG@10", "NDCG@20", "MRR"]
        header = "| Model | Best epoch | " + " | ".join(f"Full {x}" for x in labels) + " |"
    else:
        labels = ["HR@1", "HR@5", "HR@10", "HR@20", "NDCG@1", "NDCG@5", "NDCG@10", "NDCG@20", "MRR"]
        header = "| Model | Best epoch | " + " | ".join(f"Sampled {x}" for x in labels) + " |"
    sep = "| --- | ---: | " + " | ".join("---:" for _ in keys) + " |"
    lines = [header, sep]
    for row in rows:
        cells = []
        for key in keys:
            text = fmt(row[split][key])
            if abs(row[split][key] - best[key]) < 1e-12:
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {row['name']} | {row['ep']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    datasets = [
        "LastFM",
        "Amazon-Sports-Long-20-2core",
        "Amazon-Beauty-Long-20-2core",
        "Amazon-Toys-Long-10-2core",
        "Yelp-Long-20",
        "Yelp-Long-20-3core",
        "Amazon-Toys-Long-20-2core",
    ]
    out = Path(__file__).resolve().parent / "_sas_full_metrics.md"
    chunks = []
    for ds in datasets:
        rows = []
        for name, arch in MODELS:
            r = load(ds, arch)
            rows.append({"name": name, "ep": r["best_epoch"], "full_sort": r["full_sort"], "sampled_99neg": r["sampled_99neg"]})
        chunks.append(f"## {ds}\n")
        chunks.append(bold_table(rows, FULL_KEYS, "full_sort"))
        chunks.append("")
        chunks.append(bold_table(rows, SAMPLED_KEYS, "sampled_99neg"))
        chunks.append("")
    out.write_text("\n".join(chunks), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
