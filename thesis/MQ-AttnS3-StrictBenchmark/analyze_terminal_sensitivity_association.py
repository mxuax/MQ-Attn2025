"""Relate q-window terminal-replacement sensitivity to clean accuracy change."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from strict_data import load_strict_splits


def load_jsonl(path: Path) -> dict[int, dict]:
    records = {
        record["user_id"]: record
        for record in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    }
    if not records:
        raise ValueError(f"No records in {path}.")
    return records


def bootstrap_correlation(x: np.ndarray, y: np.ndarray, iterations: int, rng: np.random.Generator) -> dict:
    observed = float(np.corrcoef(x, y)[0, 1])
    indices = rng.integers(0, len(x), size=(iterations, len(x)))
    values = np.asarray([np.corrcoef(x[index], y[index])[0, 1] for index in indices])
    values = values[np.isfinite(values)]
    return {
        "pearson_r": observed,
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "bootstrap_p_two_sided": float(
            min(1.0, 2 * min(np.mean(values <= 0), np.mean(values >= 0)))
        ),
    }


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Average tied ranks without introducing a SciPy dependency."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def partial_correlation(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> float:
    design = np.column_stack((np.ones(len(x)), controls))
    x_residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    y_residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.corrcoef(x_residual, y_residual)[0, 1])


def bootstrap_statistic(values, statistic, iterations: int, rng: np.random.Generator, key: str) -> dict:
    observed = statistic(np.arange(len(values[0])))
    samples = np.asarray([statistic(rng.integers(0, len(values[0]), len(values[0]))) for _ in range(iterations)])
    samples = samples[np.isfinite(samples)]
    return {
        key: float(observed),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "bootstrap_p_two_sided": float(min(1.0, 2 * min(np.mean(samples <= 0), np.mean(samples >= 0)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap association between q-minus-q1 clean NDCG and terminal replacement sensitivity."
    )
    parser.add_argument("--q1_clean", type=Path, required=True)
    parser.add_argument("--windowed_clean", type=Path, required=True)
    parser.add_argument("--q1_terminal", type=Path, required=True)
    parser.add_argument("--windowed_terminal", type=Path, required=True)
    parser.add_argument("--data_file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()

    q1_clean = load_jsonl(args.q1_clean)
    windowed_clean = load_jsonl(args.windowed_clean)
    q1_terminal = load_jsonl(args.q1_terminal)
    windowed_terminal = load_jsonl(args.windowed_terminal)
    user_ids = sorted(q1_clean)
    if any(set(records) != set(user_ids) for records in (windowed_clean, q1_terminal, windowed_terminal)):
        raise ValueError("All clean and terminal files must contain identical users.")

    clean_delta = np.asarray(
        [windowed_clean[user_id]["ndcg@10"] - q1_clean[user_id]["ndcg@10"] for user_id in user_ids]
    )
    # Negative values mean the windowed model is less ranking-consistent than q1.
    terminal_consistency_delta = np.asarray(
        [
            windowed_terminal[user_id]["consistency"]["jaccard@10"]
            - q1_terminal[user_id]["consistency"]["jaccard@10"]
            for user_id in user_ids
        ]
    )
    clean_hit_delta = np.asarray(
        [windowed_clean[user_id]["hit@10"] - q1_clean[user_id]["hit@10"] for user_id in user_ids]
    )
    _, raw_sequences, train_sequences, _ = load_strict_splits(args.data_file)
    train_frequency = Counter(item for sequence in train_sequences for item in sequence)
    controls = np.asarray(
        [
            [
                q1_clean[user_id]["rank"],
                len(raw_sequences[user_id]) - 1,
                np.log1p(train_frequency[raw_sequences[user_id][-1]]),
            ]
            for user_id in user_ids
        ],
        dtype=float,
    )
    rng = np.random.default_rng(args.seed)

    def spearman(indices, clean_outcome):
        return np.corrcoef(
            average_ranks(clean_outcome[indices]),
            average_ranks(terminal_consistency_delta[indices]),
        )[0, 1]

    def partial(indices):
        return partial_correlation(
            clean_delta[indices],
            terminal_consistency_delta[indices],
            controls[indices],
        )

    result = {
        "protocol": "terminal_sensitivity_clean_accuracy_association_v1",
        "users": len(user_ids),
        "terminal_perturbation": "last_item_replacement_random",
        "clean_metric": "windowed_minus_q1_ndcg@10",
        "sensitivity_metric": "windowed_minus_q1_jaccard@10",
        "interpretation": (
            "A positive correlation means users with larger relative terminal-consistency loss "
            "also tend to have larger relative clean NDCG loss."
        ),
        "pearson_ndcg@10": bootstrap_correlation(clean_delta, terminal_consistency_delta, args.iterations, rng),
        "spearman_ndcg@10": bootstrap_statistic(
            (clean_delta, terminal_consistency_delta),
            lambda indices: spearman(indices, clean_delta),
            args.iterations,
            rng,
            "spearman_rho",
        ),
        "spearman_hit@10": bootstrap_statistic(
            (clean_hit_delta, terminal_consistency_delta),
            lambda indices: spearman(indices, clean_hit_delta),
            args.iterations,
            rng,
            "spearman_rho",
        ),
        "partial_pearson_ndcg@10": bootstrap_statistic(
            (clean_delta, terminal_consistency_delta),
            partial,
            args.iterations,
            rng,
            "partial_pearson_r",
        ),
        "controls": ["q1_target_rank", "history_length", "log_target_train_frequency"],
        "iterations": args.iterations,
        "seed": args.seed,
        "caveat": "Association over fixed one-seed checkpoints is not causal or multi-seed evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
