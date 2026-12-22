"""Complete registered, user-clustered inference for Yelp H1--H3.

This post-hoc statistical completion uses only the matched q=2/3/5 reports.
It deliberately reports uncertainty for fixed checkpoints rather than treating
the 3 repeated q rows per user as independent observations.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


OUTCOMES = ("delta_hit@10", "delta_ndcg@10")
FEATURES = {
    "H1_repeat_rate": ("repeat_rate", ("log_target_train_frequency",)),
    "H1_window_unique_ratio": ("window_unique_ratio", ("repeat_rate", "log_target_train_frequency")),
    "H2_local_attribute_coherence": (
        "window_attribute_coherence",
        ("repeat_rate", "log_target_train_frequency"),
    ),
    "H3_log_target_frequency": ("log_target_train_frequency", ("repeat_rate", "target_attribute_count")),
    "H3_target_attribute_count": (
        "target_attribute_count",
        ("repeat_rate", "log_target_train_frequency"),
    ),
}
STRATA = {
    "H1_repeat_rate": "repeat_group",
    "H1_window_unique_ratio": "window_unique_ratio_group",
    "H2_local_attribute_coherence": "coherence_tertile",
    "H3_target_frequency": "target_frequency_group",
    "H3_target_attributes": "target_attribute_group",
}


def load(path: Path) -> tuple[int, dict[int, dict]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("protocol") != "window_mechanism_stratification_v1":
        raise ValueError(f"Unsupported report: {path}")
    records = {row["user_id"]: row for row in report["per_user"]}
    if len(records) != report["users"]:
        raise ValueError(f"Duplicate user IDs in {path}")
    return int(report["window_size"]), records


def numeric(row: dict, field: str) -> float:
    if field == "log_target_train_frequency":
        return float(np.log1p(row["target_train_frequency"]))
    return float(row[field])


def fit_interaction(q: np.ndarray, main: np.ndarray, controls: list[np.ndarray], y: np.ndarray) -> float:
    columns = [np.ones(len(y)), q, main, *(controls or []), q * main]
    return float(np.linalg.lstsq(np.column_stack(columns), y, rcond=None)[0][-1])


def cluster_interaction(
    reports: list[tuple[int, dict[int, dict]]],
    main_field: str,
    controls: tuple[str, ...],
    outcome: str,
    iterations: int,
    rng: np.random.Generator,
) -> dict:
    user_ids = sorted(reports[0][1])
    q = np.asarray([window for window, _ in reports], dtype=float)
    main = np.asarray([[numeric(rows[user], main_field) for _, rows in reports] for user in user_ids])
    control_arrays = [
        np.asarray([[numeric(rows[user], control) for _, rows in reports] for user in user_ids])
        for control in controls
    ]
    y = np.asarray([[rows[user][outcome] for _, rows in reports] for user in user_ids])

    def coefficient(indices: np.ndarray) -> float:
        stacked_main = main[indices].reshape(-1)
        scale = stacked_main.std()
        if scale == 0:
            return float("nan")
        standard_main = (stacked_main - stacked_main.mean()) / scale
        standard_controls = []
        for values in control_arrays:
            flattened = values[indices].reshape(-1)
            denominator = flattened.std()
            standard_controls.append(
                (flattened - flattened.mean()) / denominator if denominator else np.zeros_like(flattened)
            )
        return fit_interaction(
            np.tile(q, len(indices)),
            standard_main,
            standard_controls,
            y[indices].reshape(-1),
        )

    observed = coefficient(np.arange(len(user_ids)))
    samples = np.asarray([coefficient(rng.integers(0, len(user_ids), len(user_ids))) for _ in range(iterations)])
    samples = samples[np.isfinite(samples)]
    return {
        "interaction_coefficient": observed,
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "bootstrap_p_two_sided": float(min(1.0, 2 * min(np.mean(samples <= 0), np.mean(samples >= 0)))),
    }


def stratum_differences(
    reports: list[tuple[int, dict[int, dict]]], field: str, outcome: str, iterations: int, rng: np.random.Generator
) -> dict:
    result = {}
    for window, records in reports:
        groups: dict[str, np.ndarray] = {}
        for group in sorted({row[field] for row in records.values()}):
            groups[group] = np.asarray(
                [row[outcome] for _, row in sorted(records.items()) if row[field] == group], dtype=float
            )
        comparisons = {}
        for left, right in combinations(groups, 2):
            if not len(groups[left]) or not len(groups[right]):
                continue
            observed = float(groups[right].mean() - groups[left].mean())
            samples = np.asarray(
                [
                    groups[right][rng.integers(0, len(groups[right]), len(groups[right]))].mean()
                    - groups[left][rng.integers(0, len(groups[left]), len(groups[left]))].mean()
                    for _ in range(iterations)
                ]
            )
            comparisons[f"{right}_minus_{left}"] = {
                "left_users": len(groups[left]),
                "right_users": len(groups[right]),
                "difference": observed,
                "ci95_low": float(np.quantile(samples, 0.025)),
                "ci95_high": float(np.quantile(samples, 0.975)),
                "bootstrap_p_two_sided": float(
                    min(1.0, 2 * min(np.mean(samples <= 0), np.mean(samples >= 0)))
                ),
            }
        result[str(window)] = comparisons
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()
    reports = sorted(load(path) for path in args.reports)
    users = sorted(reports[0][1])
    if len(reports) < 2 or any(sorted(rows) != users for _, rows in reports[1:]):
        raise ValueError("Need at least two reports with identical user IDs.")

    rng = np.random.default_rng(args.seed)
    result = {
        "protocol": "registered_mechanism_confirmatory_inference_v1",
        "users": len(users),
        "window_sizes": [window for window, _ in reports],
        "iterations": args.iterations,
        "seed": args.seed,
        "controlled_q_feature_interactions": {
            name: {
                outcome: cluster_interaction(reports, feature, controls, outcome, args.iterations, rng)
                for outcome in OUTCOMES
            }
            for name, (feature, controls) in FEATURES.items()
        },
        "within_q_between_stratum_differences": {
            name: {
                outcome: stratum_differences(reports, field, outcome, args.iterations, rng)
                for outcome in OUTCOMES
            }
            for name, field in STRATA.items()
        },
        "caveat": (
            "All intervals resample fixed test users. Multiple reported strata are descriptive "
            "and do not establish causality or multi-seed training robustness."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["controlled_q_feature_interactions"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
