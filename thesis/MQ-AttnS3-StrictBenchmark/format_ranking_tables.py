"""Format ranking-table cells: best/second-best + paired-permutation stars.

Stars mark a positive window-minus-baseline lift whose two-sided paired
sign-flip permutation test has p < 0.05 (10,000 flips, seed 20260822).
This is test-user inference on seed 42, not a multi-seed training test.
Bootstrap percentile CIs remain in the JSON as a descriptive interval.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SAS = ROOT.parent / "MQ-AttnSAS-StrictBenchmark"
sys.path.insert(0, str(ROOT))

from paired_bootstrap import (  # noqa: E402
    METRICS,
    load_records,
    paired_bootstrap,
    paired_permutation_test,
)

ITERATIONS = 10_000
SEED = 20260822
ALPHA = 0.05
OUT = ROOT / "output" / "diagnostics" / "ranking_table_markup.json"

def sas_full_sort(dataset: str, architecture: str) -> Path:
    return (
        SAS
        / "output"
        / "strict_matched_v1"
        / dataset
        / f"{architecture}-h128-t200-seed42"
        / "test_full_sort_per_user.jsonl"
    )


def sas_miq_windows(dataset: str, queries: tuple[int, ...] = (2, 3, 5, 7, 10)) -> dict[str, Path]:
    return {f"q{q}": sas_full_sort(dataset, f"sas_miq_q{q}") for q in queries}


# SAS main (maxlen 200, keep-target full-sort jsonl)
PAIRS: list[dict] = [
    # S3 main
    {
        "table": "s3-main",
        "block": "LastFM",
        "baseline": ROOT / "output/strict_matched_v1/LastFM/q1-h128-seed42/test_full_sort_per_user.jsonl",
        "windows": {
            "q2": ROOT / "output/strict_matched_v1/LastFM/windowed_q2-h128-seed42/test_full_sort_per_user.jsonl",
            "q3": ROOT / "output/strict_matched_v1/LastFM/windowed_q3-h128-seed42/test_full_sort_per_user.jsonl",
            "q5": ROOT / "output/strict_matched_v1/LastFM/windowed_q5-h128-seed42/test_full_sort_per_user.jsonl",
        },
    },
    {
        "table": "s3-main",
        "block": "Sports Long-20",
        "baseline": ROOT
        / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/q1-h128-seed42/test_full_sort_per_user.jsonl",
        "windows": {
            "q2": ROOT
            / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/windowed_q2-h128-seed42/test_full_sort_per_user.jsonl",
            "q3": ROOT
            / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/windowed_q3-h128-seed42/test_full_sort_per_user.jsonl",
            "q5": ROOT
            / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/windowed_q5-h128-seed42/test_full_sort_per_user.jsonl",
        },
    },
    {
        "table": "s3-main",
        "block": "Beauty Long-20",
        "baseline": ROOT
        / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/q1-h128-seed42/test_full_sort_per_user.jsonl",
        "windows": {
            "q2": ROOT
            / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/windowed_q2-h128-seed42/test_full_sort_per_user.jsonl",
            "q3": ROOT
            / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/windowed_q3-h128-seed42/test_full_sort_per_user.jsonl",
            "q5": ROOT
            / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/windowed_q5-h128-seed42/test_full_sort_per_user.jsonl",
        },
    },
    {
        "table": "s3-main",
        "block": "Toys Long-10",
        "baseline": ROOT
        / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/q1-h128-seed42/test_full_sort_per_user.jsonl",
        "windows": {
            "q2": ROOT
            / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/windowed_q2-h128-seed42/test_full_sort_per_user.jsonl",
            "q3": ROOT
            / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/windowed_q3-h128-seed42/test_full_sort_per_user.jsonl",
            "q5": ROOT
            / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/windowed_q5-h128-seed42/test_full_sort_per_user.jsonl",
        },
    },
    # SAS main (T=200, keep-target full-sort)
    {
        "table": "sas-portability",
        "block": "MovieLens-1M",
        "baseline": sas_full_sort("ml-1m", "sasrec"),
        "windows": sas_miq_windows("ml-1m"),
    },
    {
        "table": "sas-portability",
        "block": "LastFM",
        "baseline": sas_full_sort("LastFM", "sasrec"),
        "windows": sas_miq_windows("LastFM"),
    },
    {
        "table": "sas-portability",
        "block": "Sports Long-20",
        "baseline": sas_full_sort("Amazon-Sports-Long-20-2core", "sasrec"),
        "windows": sas_miq_windows("Amazon-Sports-Long-20-2core"),
    },
    {
        "table": "sas-portability",
        "block": "Beauty Long-20",
        "baseline": sas_full_sort("Amazon-Beauty-Long-20-2core", "sasrec"),
        "windows": sas_miq_windows("Amazon-Beauty-Long-20-2core"),
    },
    {
        "table": "sas-portability",
        "block": "Toys Long-10",
        "baseline": sas_full_sort("Amazon-Toys-Long-10-2core", "sasrec"),
        "windows": sas_miq_windows("Amazon-Toys-Long-10-2core"),
    },
    # SAS Yelp (T=200 jsonl already uses keep-target)
    {
        "table": "app-yelp",
        "block": "Yelp Long-20",
        "baseline": sas_full_sort("Yelp-Long-20", "sasrec"),
        "windows": sas_miq_windows("Yelp-Long-20"),
    },
    {
        "table": "app-yelp",
        "block": "Yelp 3-core",
        "baseline": sas_full_sort("Yelp-Long-20-3core", "sasrec"),
        "windows": sas_miq_windows("Yelp-Long-20-3core"),
    },
    # SAS Toys Long-20
    {
        "table": "app-toys20",
        "block": "Toys Long-20",
        "baseline": sas_full_sort("Amazon-Toys-Long-20-2core", "sasrec"),
        "windows": sas_miq_windows("Amazon-Toys-Long-20-2core"),
    },
    # S3 sampled
    {
        "table": "app-s3-sampled",
        "block": "LastFM",
        "baseline": ROOT / "output/strict_matched_v1/LastFM/q1-h128-seed42/test_sampled_99neg_per_user.jsonl",
        "windows": {
            "q2": ROOT / "output/strict_matched_v1/LastFM/windowed_q2-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q3": ROOT / "output/strict_matched_v1/LastFM/windowed_q3-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q5": ROOT / "output/strict_matched_v1/LastFM/windowed_q5-h128-seed42/test_sampled_99neg_per_user.jsonl",
        },
    },
    {
        "table": "app-s3-sampled",
        "block": "Sports",
        "baseline": ROOT
        / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/q1-h128-seed42/test_sampled_99neg_per_user.jsonl",
        "windows": {
            "q2": ROOT
            / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/windowed_q2-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q3": ROOT
            / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/windowed_q3-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q5": ROOT
            / "output/amazon_sports_long20_2core_s3aligned/strict_matched_v1/Amazon-Sports-Long-20-2core/windowed_q5-h128-seed42/test_sampled_99neg_per_user.jsonl",
        },
    },
    {
        "table": "app-s3-sampled",
        "block": "Beauty",
        "baseline": ROOT
        / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/q1-h128-seed42/test_sampled_99neg_per_user.jsonl",
        "windows": {
            "q2": ROOT
            / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/windowed_q2-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q3": ROOT
            / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/windowed_q3-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q5": ROOT
            / "output/amazon_beauty_long20_2core_s3official/strict_matched_v1/Amazon-Beauty-Long-20-2core/windowed_q5-h128-seed42/test_sampled_99neg_per_user.jsonl",
        },
    },
    {
        "table": "app-s3-sampled",
        "block": "Toys Long-10",
        "baseline": ROOT
        / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/q1-h128-seed42/test_sampled_99neg_per_user.jsonl",
        "windows": {
            "q2": ROOT
            / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/windowed_q2-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q3": ROOT
            / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/windowed_q3-h128-seed42/test_sampled_99neg_per_user.jsonl",
            "q5": ROOT
            / "output/amazon_toys_long10_2core_s3aligned/strict_matched_v1/Amazon-Toys-Long-10-2core/windowed_q5-h128-seed42/test_sampled_99neg_per_user.jsonl",
        },
    },
    # S3 Yelp keep-target
    {
        "table": "app-s3-yelp",
        "block": "5-core",
        "baseline": ROOT
        / "output/diagnostics_s3scale_h64_ft100/strict_matched_v1/Yelp-Long-20/q1-h64-seed42/test_full_sort_per_user.keep_target.jsonl",
        "windows": {
            "q2": ROOT
            / "output/diagnostics_s3scale_h64_ft100/strict_matched_v1/Yelp-Long-20/windowed_q2-h64-seed42/test_full_sort_per_user.keep_target.jsonl",
            "q3": ROOT
            / "output/diagnostics_s3scale_h64_ft100/strict_matched_v1/Yelp-Long-20/windowed_q3-h64-seed42/test_full_sort_per_user.keep_target.jsonl",
            "q5": ROOT
            / "output/diagnostics_s3scale_h64_ft100/strict_matched_v1/Yelp-Long-20/windowed_q5-h64-seed42/test_full_sort_per_user.keep_target.jsonl",
        },
    },
    {
        "table": "app-s3-yelp",
        "block": "3-core",
        "baseline": ROOT
        / "output/diagnostics_yelp_long20_3core_h64_ft100/strict_matched_v1/Yelp-Long-20-3core/q1-h64-seed42/test_full_sort_per_user.keep_target.jsonl",
        "windows": {
            "q2": ROOT
            / "output/diagnostics_yelp_long20_3core_h64_ft100/strict_matched_v1/Yelp-Long-20-3core/windowed_q2-h64-seed42/test_full_sort_per_user.keep_target.jsonl",
        },
    },
]


def mean_metric(records: dict[int, dict], metric: str) -> float:
    if metric == "mrr":
        return float(np.mean([1.0 / (r["rank"] + 1) for r in records.values()]))
    return float(np.mean([r[metric] for r in records.values()]))


def fmt4(value: float) -> str:
    return f"{value:.4f}"


def latex_cell(value: float, rank: str, star: bool) -> str:
    text = fmt4(value)
    if rank == "best":
        text = rf"\textbf{{{text}}}"
    elif rank == "second":
        text = rf"\underline{{{text}}}"
    if star:
        text = text + r"$^*$"
    return text


def ranks_for_column(values: list[float]) -> list[str]:
    unique = sorted(set(round(v, 8) for v in values), reverse=True)
    best = unique[0]
    second = unique[1] if len(unique) > 1 else None
    out = []
    for value in values:
        rounded = round(value, 8)
        if rounded == best:
            out.append("best")
        elif second is not None and rounded == second:
            out.append("second")
        else:
            out.append("plain")
    return out


def compare_pair(
    baseline_path: Path,
    window_path: Path,
    rng: np.random.Generator,
    perm_rng: np.random.Generator,
) -> dict:
    q1 = load_records(baseline_path)
    windowed = load_records(window_path)
    if set(q1) != set(windowed):
        raise ValueError(f"user mismatch:\n  {baseline_path}\n  {window_path}")
    user_ids = sorted(q1)
    baseline = [q1[uid] for uid in user_ids]
    treatment = [windowed[uid] for uid in user_ids]
    for left, right in zip(baseline, treatment):
        if left["target_item"] != right["target_item"]:
            raise ValueError(f"target mismatch {left['user_id']}")
    metrics = {
        metric: paired_bootstrap(baseline, treatment, metric, ITERATIONS, rng) for metric in METRICS
    }
    permutation = {
        metric: paired_permutation_test(baseline, treatment, metric, ITERATIONS, perm_rng)
        for metric in METRICS
    }
    means = {metric: mean_metric(windowed, metric) for metric in METRICS}
    baseline_means = {metric: mean_metric(q1, metric) for metric in METRICS}
    stars = {
        metric: (
            permutation[metric]["difference_windowed_minus_q1"] > 0
            and permutation[metric]["permutation_p_two_sided"] < ALPHA
        )
        for metric in METRICS
    }
    return {
        "n": len(user_ids),
        "baseline_means": baseline_means,
        "means": means,
        "stars": stars,
        "bootstrap": metrics,
        "permutation": permutation,
    }


def emit_block(spec: dict, rng: np.random.Generator, perm_rng: np.random.Generator) -> dict:
    windows = {name: path for name, path in spec["windows"].items() if path.exists()}
    missing = [name for name in spec["windows"] if name not in windows]
    if missing:
        print(f"  skip missing {spec['table']} / {spec['block']}: {', '.join(missing)}", flush=True)
    models = ["baseline"] + list(windows)
    per_model = {}
    baseline_records = load_records(spec["baseline"])
    per_model["baseline"] = {
        "means": {metric: mean_metric(baseline_records, metric) for metric in METRICS},
        "stars": {metric: False for metric in METRICS},
        "n": len(baseline_records),
    }
    for name, path in windows.items():
        print(f"  test {spec['table']} / {spec['block']} / {name}", flush=True)
        per_model[name] = compare_pair(spec["baseline"], path, rng, perm_rng)
    ranks = {}
    for metric in METRICS:
        column = [per_model[name]["means"][metric] for name in models]
        ranks[metric] = dict(zip(models, ranks_for_column(column)))
    lines = []
    for name in models:
        cells = [
            latex_cell(
                per_model[name]["means"][metric],
                ranks[metric][name],
                per_model[name]["stars"][metric],
            )
            for metric in METRICS
        ]
        lines.append(f"{name}: " + " & ".join(cells))
    return {
        "table": spec["table"],
        "block": spec["block"],
        "n": per_model["baseline"]["n"],
        "models": per_model,
        "ranks": ranks,
        "latex_lines": lines,
    }


def main() -> None:
    wanted = set(sys.argv[1:])
    rng = np.random.default_rng(SEED)
    perm_rng = np.random.default_rng(SEED)
    payload = []
    if wanted and OUT.exists():
        payload = json.loads(OUT.read_text(encoding="utf-8"))
        payload = [block for block in payload if block["table"] not in wanted]
        print(f"reuse {len(payload)} existing markup blocks outside {sorted(wanted)}")
    print("BEGIN RANKING MARKUP")
    for spec in PAIRS:
        if wanted and spec["table"] not in wanted:
            continue
        missing_required = [] if spec["baseline"].exists() else [spec["baseline"]]
        if missing_required:
            print(f"SKIP {spec['table']} / {spec['block']}: missing {missing_required[0]}")
            continue
        block = emit_block(spec, rng, perm_rng)
        payload.append(block)
        print(f"=== {block['table']} / {block['block']} n={block['n']} ===")
        for line in block["latex_lines"]:
            print(line)
        starred = []
        for name, info in block["models"].items():
            if name == "baseline":
                continue
            hits = [m for m, flag in info["stars"].items() if flag]
            if hits:
                starred.append(f"{name}: {', '.join(hits)}")
        print("stars:", "; ".join(starred) if starred else "none")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def default(obj):
        if isinstance(obj, (np.bool_, np.floating, np.integer)):
            return obj.item()
        raise TypeError(type(obj))

    slim = []
    for block in payload:
        models = {}
        for name, info in block["models"].items():
            models[name] = {
                "means": info["means"],
                "stars": info["stars"],
            }
            if "bootstrap" in info:
                models[name]["ci"] = {
                    metric: {
                        "diff": info["bootstrap"][metric]["difference_windowed_minus_q1"],
                        "low": info["bootstrap"][metric]["ci95_low"],
                        "high": info["bootstrap"][metric]["ci95_high"],
                        "bootstrap_p": info["bootstrap"][metric]["bootstrap_p_two_sided"],
                        "p": info["permutation"][metric]["permutation_p_two_sided"],
                    }
                    for metric in METRICS
                }
            elif "ci" in info:
                models[name]["ci"] = info["ci"]
        slim.append(
            {
                "table": block["table"],
                "block": block["block"],
                "n": block["n"],
                "models": models,
                "latex_lines": block["latex_lines"],
            }
        )
    OUT.write_text(json.dumps(slim, ensure_ascii=False, indent=2, default=default) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
