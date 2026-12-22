"""LastFM user-level correlates of terminal-replacement top-1 flips.

Uses existing full-sort per-user JSONL: original target rank and history
length versus PCA@1. Scores/margins are not in those files, so this is a
rank/length diagnostic, not a Jacobian.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LASTFM = ROOT / "output" / "strict_matched_v1" / "LastFM"
DATA = ROOT.parent / "MQ-AttnS3" / "data" / "LastFM.txt"
OUT = ROOT / "output" / "strict_matched_v1" / "LastFM" / "last_item_user_factors_h128.json"
WINDOWS = {
    "q1": LASTFM / "q1-h128-seed42" / "noise_consistency" / "last_item_replacement_random_full_sort_per_user.jsonl",
    "q2": LASTFM
    / "windowed_q2-h128-seed42"
    / "noise_consistency"
    / "fixed_original_history_last_item_replacement_random_full_sort_per_user.jsonl",
    "q3": LASTFM
    / "windowed_q3-h128-seed42"
    / "noise_consistency"
    / "fixed_original_history_last_item_replacement_random_full_sort_per_user.jsonl",
    "q5": LASTFM
    / "windowed_q5-h128-seed42"
    / "noise_consistency"
    / "last_item_replacement_random_full_sort_per_user.jsonl",
}


def lengths() -> list[int]:
    out = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        items = [int(x) for x in line.split()[1:]]
        out.append(len(items) - 1)
    return out


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: list[dict], history_lengths: list[int]) -> dict:
    pca = np.array([row["consistency"]["pca@1"] for row in records], dtype=float)
    ranks = np.array([row["base"]["rank"] for row in records], dtype=float)
    lengths_arr = np.array([history_lengths[row["user_id"]] for row in records], dtype=float)
    copy_in_top20 = np.array(
        [
            int(
                row.get("perturbation_metadata", {}).get("replacement_item") in row["perturbed"]["top_items"]
            )
            for row in records
        ],
        dtype=float,
    )
    easy = ranks < 10
    hard = ranks >= 100
    short = lengths_arr <= np.median(lengths_arr)
    return {
        "n": int(len(records)),
        "pca@1": float(pca.mean()),
        "mean_base_rank": float(ranks.mean()),
        "median_history_len": float(np.median(lengths_arr)),
        "pca@1_base_rank_lt10": float(pca[easy].mean()) if easy.any() else None,
        "pca@1_base_rank_ge100": float(pca[hard].mean()) if hard.any() else None,
        "pca@1_short_history": float(pca[short].mean()),
        "pca@1_long_history": float(pca[~short].mean()),
        "replacement_in_perturbed_top20": float(copy_in_top20.mean()),
        "spearman_rank_vs_flip": float(
            _spearman(ranks, 1.0 - pca)
        ),
        "spearman_length_vs_flip": float(_spearman(lengths_arr, 1.0 - pca)),
    }


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = left.argsort().argsort().astype(float)
    right_rank = right.argsort().argsort().astype(float)
    if left_rank.std() == 0 or right_rank.std() == 0:
        return float("nan")
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def main() -> None:
    history_lengths = lengths()
    payload = {}
    for name, path in WINDOWS.items():
        if not path.exists():
            payload[name] = {"missing": str(path)}
            continue
        payload[name] = summarize(load_jsonl(path), history_lengths)
        print(name, json.dumps(payload[name], indent=2))
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
