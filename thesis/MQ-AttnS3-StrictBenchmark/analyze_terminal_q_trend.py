"""Test whether terminal-replacement consistency changes monotonically with q."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("pca@1", "jaccard@10", "rbo@10")


def load(path: Path) -> dict[int, dict]:
    return {row["user_id"]: row for row in (json.loads(line) for line in path.read_text().splitlines() if line)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q1", type=Path, required=True)
    parser.add_argument("--windowed", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()
    q1 = load(args.q1)
    windows = sorted((int(path.parent.parent.name.split("_q")[1].split("-")[0]), load(path)) for path in args.windowed)
    user_ids = sorted(q1)
    if len(windows) < 2 or any(sorted(records) != user_ids for _, records in windows):
        raise ValueError("Need >=2 windowed files with the same users as q1.")
    q = np.asarray([window for window, _ in windows], dtype=float)
    rng = np.random.default_rng(args.seed)
    trends = {}
    for metric in METRICS:
        differences = np.asarray(
            [[records[user]["consistency"][metric] - q1[user]["consistency"][metric] for _, records in windows]
             for user in user_ids],
            dtype=float,
        )
        def slope(indices: np.ndarray) -> float:
            return float(np.linalg.lstsq(
                np.column_stack((np.ones(len(indices) * len(q)), np.tile(q, len(indices)))),
                differences[indices].reshape(-1),
                rcond=None,
            )[0][1])
        observed = slope(np.arange(len(user_ids)))
        values = np.asarray([slope(rng.integers(0, len(user_ids), len(user_ids))) for _ in range(args.iterations)])
        trends[metric] = {
            "slope_per_query": observed,
            "ci95_low": float(np.quantile(values, 0.025)),
            "ci95_high": float(np.quantile(values, 0.975)),
            "bootstrap_p_two_sided": float(min(1.0, 2 * min(np.mean(values <= 0), np.mean(values >= 0)))),
        }
    result = {
        "protocol": "terminal_replacement_q_trend_bootstrap_v1",
        "candidate_policy": "fixed_original_history",
        "perturbation": "last_item_replacement_random",
        "window_sizes": q.astype(int).tolist(),
        "users": len(user_ids),
        "metrics": trends,
        "caveat": "Fixed-checkpoint, test-user-resampling inference only.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
