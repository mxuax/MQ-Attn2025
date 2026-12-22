"""Bootstrap user-clustered q-window mechanism interactions.

Each input is an ``analyze_window_mechanisms.py`` report for one q value.  The
same users occur in every report, so resampling is done at the user level and
keeps all q rows from a sampled user together.  This avoids treating repeated
measurements from a fixed checkpoint as independent users.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


MECHANISMS = {
    "H1_repeat_rate": "repeat_rate",
    "H2_local_attribute_coherence": "window_attribute_coherence",
    "H3_log_target_frequency": "log_target_train_frequency",
    "H3_target_attribute_count": "target_attribute_count",
}
METRICS = ("delta_hit@10", "delta_ndcg@10")


def load_report(path: Path) -> tuple[int, dict[int, dict]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("protocol") != "window_mechanism_stratification_v1":
        raise ValueError(f"{path} is not a mechanism-stratification report.")
    records = {record["user_id"]: record for record in report["per_user"]}
    if len(records) != report["users"]:
        raise ValueError(f"{path} has duplicate or missing user IDs.")
    return int(report["window_size"]), records


def feature(record: dict, name: str) -> float:
    if name == "log_target_train_frequency":
        return float(np.log1p(record["target_train_frequency"]))
    return float(record[name])


def interaction_coefficient(q_values: np.ndarray, values: np.ndarray, delta: np.ndarray) -> float:
    """Fit delta ~ 1 + q + standardized-feature + q*standardized-feature."""
    scale = values.std()
    if scale == 0:
        return float("nan")
    standardized = (values - values.mean()) / scale
    design = np.column_stack((np.ones(len(delta)), q_values, standardized, q_values * standardized))
    return float(np.linalg.lstsq(design, delta, rcond=None)[0][-1])


def bootstrap_interaction(
    q_values: np.ndarray,
    values_by_user: np.ndarray,
    deltas_by_user: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
) -> dict:
    user_count, query_count = deltas_by_user.shape
    flat_q = np.tile(q_values, user_count)
    observed = interaction_coefficient(flat_q, values_by_user.reshape(-1), deltas_by_user.reshape(-1))
    samples = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        user_indices = rng.integers(0, user_count, size=user_count)
        samples[iteration] = interaction_coefficient(
            flat_q,
            values_by_user[user_indices].reshape(-1),
            deltas_by_user[user_indices].reshape(-1),
        )
    samples = samples[np.isfinite(samples)]
    return {
        "interaction_coefficient": observed,
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "bootstrap_p_two_sided": float(
            min(1.0, 2 * min(np.mean(samples <= 0), np.mean(samples >= 0)))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap user-clustered q-by-mechanism interactions from q2/q3/q5 reports."
    )
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()
    if args.iterations < 100:
        raise ValueError("--iterations must be at least 100.")

    loaded = sorted(load_report(path) for path in args.reports)
    q_values = np.asarray([q for q, _ in loaded], dtype=float)
    if len(set(q_values)) != len(q_values) or len(q_values) < 2:
        raise ValueError("Provide reports for at least two distinct window sizes.")
    user_ids = sorted(loaded[0][1])
    if any(sorted(records) != user_ids for _, records in loaded[1:]):
        raise ValueError("All reports must contain the identical user set.")

    rng = np.random.default_rng(args.seed)
    interactions = {}
    for mechanism, field in MECHANISMS.items():
        values = np.asarray(
            [[feature(records[user_id], field) for _, records in loaded] for user_id in user_ids],
            dtype=float,
        )
        interactions[mechanism] = {
            metric: bootstrap_interaction(
                q_values,
                values,
                np.asarray(
                    [[records[user_id][metric] for _, records in loaded] for user_id in user_ids],
                    dtype=float,
                ),
                args.iterations,
                rng,
            )
            for metric in METRICS
        }

    result = {
        "protocol": "user_clustered_q_window_mechanism_interaction_bootstrap_v1",
        "reports": [str(path) for path in args.reports],
        "window_sizes": q_values.astype(int).tolist(),
        "users": len(user_ids),
        "iterations": args.iterations,
        "seed": args.seed,
        "models": (
            "per-user delta = windowed model minus q1; OLS interaction is "
            "delta ~ 1 + q + standardized mechanism feature + q*feature"
        ),
        "interactions": interactions,
        "caveat": (
            "This is uncertainty over fixed test users and fixed one-seed checkpoints. "
            "It does not establish multi-seed training robustness or causality."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
