"""Paired bootstrap q5-minus-q1 consistency differences from per-user JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


CONSISTENCY_KEYS = (
    "pca@1", "jaccard@5", "jaccard@10", "jaccard@20",
    "intersection@5", "intersection@10", "intersection@20", "rbo@10",
)
DELTA_KEYS = tuple(
    f"delta_{metric}" for metric in (
        "hit@1", "hit@5", "hit@10", "hit@20", "ndcg@5", "ndcg@10", "ndcg@20",
    )
)


def load_records(path: Path) -> dict[int, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    records = {row["user_id"]: row for row in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate user ID in {path}.")
    return records


def values(records: list[dict], key: str) -> np.ndarray:
    if key in CONSISTENCY_KEYS:
        return np.asarray([record["consistency"][key] for record in records], dtype=np.float64)
    metric = key.removeprefix("delta_")
    return np.asarray([record["perturbed"][metric] - record["base"][metric] for record in records], dtype=np.float64)


def bootstrap(q1_records, q5_records, key, iterations, rng):
    q1_values, q5_values = values(q1_records, key), values(q5_records, key)
    differences = q5_values - q1_values
    replicates = differences[rng.integers(0, len(differences), size=(iterations, len(differences)))].mean(axis=1)
    return {
        "q1_mean": float(q1_values.mean()),
        "q5_mean": float(q5_values.mean()),
        "difference_q5_minus_q1": float(differences.mean()),
        "ci95_low": float(np.quantile(replicates, 0.025)),
        "ci95_high": float(np.quantile(replicates, 0.975)),
        "bootstrap_p_two_sided": float(min(1.0, 2 * min(np.mean(replicates <= 0), np.mean(replicates >= 0)))),
    }


def record_path(directory: Path, policy: str, perturbation: str, protocol: str) -> Path:
    prefixed = directory / f"{policy}_{perturbation}_{protocol}_per_user.jsonl"
    if prefixed.exists():
        return prefixed
    if policy == "fixed_original_history":
        legacy = directory / f"{perturbation}_{protocol}_per_user.jsonl"
        if legacy.exists():
            return legacy
    raise FileNotFoundError(prefixed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q1_dir", type=Path, required=True)
    parser.add_argument("--q5_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate_policy", default="fixed_original_history")
    parser.add_argument("--perturbations", nargs="+", required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260823)
    args = parser.parse_args()

    rng, results = np.random.default_rng(args.seed), {}
    for perturbation in args.perturbations:
        results[perturbation] = {}
        for protocol in ("full_sort", "sampled_99neg"):
            q1 = load_records(record_path(args.q1_dir, args.candidate_policy, perturbation, protocol))
            q5 = load_records(record_path(args.q5_dir, args.candidate_policy, perturbation, protocol))
            if set(q1) != set(q5):
                raise ValueError(f"q1/q5 user mismatch for {perturbation}/{protocol}.")
            user_ids = sorted(q1)
            q1_rows, q5_rows = [q1[user_id] for user_id in user_ids], [q5[user_id] for user_id in user_ids]
            results[perturbation][protocol] = {
                key: bootstrap(q1_rows, q5_rows, key, args.iterations, rng)
                for key in (*CONSISTENCY_KEYS, *DELTA_KEYS)
            }
    payload = {
        "method": "paired nonparametric bootstrap of q5-minus-q1 per-user consistency and accuracy-delta values",
        "candidate_policy": args.candidate_policy,
        "iterations": args.iterations,
        "seed": args.seed,
        "caveat": "Inference is over matched test users for fixed checkpoints, not over independent training seeds.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
