"""Paired bootstrap comparison for two strict-benchmark per-user result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "hit@1",
    "hit@5",
    "hit@10",
    "hit@20",
    "ndcg@5",
    "ndcg@10",
    "ndcg@20",
    "mrr",
)


def load_records(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    by_user = {record["user_id"]: record for record in records}
    if len(by_user) != len(records):
        raise ValueError(f"{path} contains duplicate user IDs.")
    return by_user


def metric_values(records: list[dict], metric: str) -> np.ndarray:
    if metric == "mrr":
        return np.asarray([1.0 / (record["rank"] + 1) for record in records], dtype=np.float64)
    return np.asarray([record[metric] for record in records], dtype=np.float64)


def paired_bootstrap(
    baseline: list[dict],
    treatment: list[dict],
    metric: str,
    iterations: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    baseline_values = metric_values(baseline, metric)
    treatment_values = metric_values(treatment, metric)
    differences = treatment_values - baseline_values
    observed = float(differences.mean())
    indices = rng.integers(0, len(differences), size=(iterations, len(differences)))
    replicates = differences[indices].mean(axis=1)
    # Percentile CI and two-sided bootstrap sign probability. Descriptive
    # interval only: ranking-table stars use paired_permutation_test.
    p_two_sided = float(2 * min(np.mean(replicates <= 0), np.mean(replicates >= 0)))
    return {
        "baseline_q1_mean": float(baseline_values.mean()),
        "windowed_mean": float(treatment_values.mean()),
        "difference_windowed_minus_q1": observed,
        "ci95_low": float(np.quantile(replicates, 0.025)),
        "ci95_high": float(np.quantile(replicates, 0.975)),
        "bootstrap_p_two_sided": min(1.0, p_two_sided),
    }


def paired_permutation_test(
    baseline: list[dict],
    treatment: list[dict],
    metric: str,
    iterations: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Two-sided paired sign-flip test of mean(treatment - baseline).

    Under the null, the two checkpoints are exchangeable within each user,
    so the sign of that user's difference is a fair coin. The Monte Carlo
    p-value uses the +1 continuity correction
    (1 + #{|perm| >= |obs|}) / (1 + iterations).
    This is test-user inference for a fixed seed-42 pair, not a multi-seed
    training test.
    """
    differences = metric_values(treatment, metric) - metric_values(baseline, metric)
    observed = float(differences.mean())
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(iterations, len(differences)))
    perm_means = (signs * differences).mean(axis=1)
    count = int(np.count_nonzero(np.abs(perm_means) >= abs(observed)))
    p_two_sided = (1.0 + count) / (1.0 + iterations)
    return {
        "difference_windowed_minus_q1": observed,
        "permutation_p_two_sided": float(min(1.0, p_two_sided)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q1", type=Path, required=True)
    parser.add_argument("--q5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260822)
    args = parser.parse_args()

    q1, windowed = load_records(args.q1), load_records(args.q5)
    if set(q1) != set(windowed):
        raise ValueError("q1 and windowed per-user files do not contain the same user IDs.")
    user_ids = sorted(q1)
    baseline, treatment = [q1[user_id] for user_id in user_ids], [windowed[user_id] for user_id in user_ids]
    for q1_record, windowed_record in zip(baseline, treatment):
        if q1_record["target_item"] != windowed_record["target_item"]:
            raise ValueError(f"Target mismatch for user {q1_record['user_id']}.")

    rng = np.random.default_rng(args.seed)
    result = {
        "method": "paired nonparametric bootstrap of per-user windowed-minus-q1 metric differences",
        "iterations": args.iterations,
        "seed": args.seed,
        "num_paired_users": len(user_ids),
        "q1_path": str(args.q1),
        "windowed_path": str(args.q5),
        "metrics": {metric: paired_bootstrap(baseline, treatment, metric, args.iterations, rng) for metric in METRICS},
        "caveat": (
            "This quantifies uncertainty over the fixed test-user set for these two checkpoints. "
            "It does not replace repeated training across random seeds."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
