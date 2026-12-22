"""CPU diagnostic: why Beauty/Toys mean lifts are unstarred.

Uses registered seed-42 full-sort per-user JSONL only. No GPU, no new
training. Subgroup permutation p-values are exploratory (uncorrected).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paired_bootstrap import load_records, metric_values, paired_permutation_test

ROOT = Path(__file__).resolve().parent
THESIS = ROOT.parent / "Template" / "figures"
OUT_JSON = ROOT / "output" / "diagnostics" / "unstarred_gains.json"
PERM_SEED = 20260822
PERM_ITERS = 10_000
RECENT_W = 3

PAIRS = [
    {
        "dataset": "LastFM",
        "miq_name": "q5",
        "role": "starred_control",
        "baseline": ROOT / "output" / "strict_matched_v1" / "LastFM" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
        "seq": ROOT.parent / "MQ-AttnS3" / "data" / "LastFM.txt",
        "attr": ROOT.parent / "MQ-AttnS3" / "data" / "LastFM_item2attributes.json",
    },
    {
        "dataset": "Sports Long-20",
        "miq_name": "q3",
        "role": "starred_control",
        "baseline": ROOT
        / "output"
        / "amazon_sports_long20_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Sports-Long-20-2core"
        / "q1-h128-seed42"
        / "test_full_sort_per_user.jsonl",
        "miq": ROOT
        / "output"
        / "amazon_sports_long20_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Sports-Long-20-2core"
        / "windowed_q3-h128-seed42"
        / "test_full_sort_per_user.jsonl",
        "seq": ROOT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core.txt",
        "attr": ROOT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core_item2attributes.json",
    },
    {
        "dataset": "Beauty Long-20",
        "miq_name": "q5",
        "role": "unstarred",
        "baseline": ROOT
        / "output"
        / "amazon_beauty_long20_2core_s3official"
        / "strict_matched_v1"
        / "Amazon-Beauty-Long-20-2core"
        / "q1-h128-seed42"
        / "test_full_sort_per_user.jsonl",
        "miq": ROOT
        / "output"
        / "amazon_beauty_long20_2core_s3official"
        / "strict_matched_v1"
        / "Amazon-Beauty-Long-20-2core"
        / "windowed_q5-h128-seed42"
        / "test_full_sort_per_user.jsonl",
        "seq": ROOT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core.txt",
        "attr": ROOT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core_item2attributes.json",
    },
    {
        "dataset": "Toys Long-10",
        "miq_name": "q3",
        "role": "unstarred",
        "baseline": ROOT
        / "output"
        / "amazon_toys_long10_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Toys-Long-10-2core"
        / "q1-h128-seed42"
        / "test_full_sort_per_user.jsonl",
        "miq": ROOT
        / "output"
        / "amazon_toys_long10_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Toys-Long-10-2core"
        / "windowed_q3-h128-seed42"
        / "test_full_sort_per_user.jsonl",
        "seq": ROOT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core.txt",
        "attr": ROOT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core_item2attributes.json",
    },
]


def _f(x: float) -> float:
    return float(x)


def perm_p(diff: np.ndarray, rng: np.random.Generator, iterations: int = PERM_ITERS) -> float:
    if diff.size == 0:
        return float("nan")
    observed = float(diff.mean())
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(iterations, diff.size))
    perm_means = (signs * diff).mean(axis=1)
    count = int(np.count_nonzero(np.abs(perm_means) >= abs(observed)))
    return float((1.0 + count) / (1.0 + iterations))


def tertile_ids(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    q33, q67 = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    labels = np.ones(values.size, dtype=np.int32)
    labels[values >= q33] = 2
    labels[values >= q67] = 3
    return labels, [float(q33), float(q67)]


def delta_stats(diff: np.ndarray) -> dict:
    n = int(diff.size)
    mean = float(diff.mean()) if n else float("nan")
    std = float(diff.std(ddof=1)) if n > 1 else 0.0
    snr = mean / (std / np.sqrt(n)) if n > 1 and std > 0 else float("nan")
    return {
        "n": n,
        "mean": mean,
        "median": float(np.median(diff)) if n else float("nan"),
        "std": std,
        "snr": float(snr),
        "pct_pos": float(np.mean(diff > 0.0)) if n else float("nan"),
        "pct_zero": float(np.mean(diff == 0.0)) if n else float("nan"),
        "pct_neg": float(np.mean(diff < 0.0)) if n else float("nan"),
    }


def hit_table(base_hit: np.ndarray, miq_hit: np.ndarray) -> dict:
    both_hit = int(np.sum((base_hit == 1) & (miq_hit == 1)))
    both_miss = int(np.sum((base_hit == 0) & (miq_hit == 0)))
    miq_only = int(np.sum((base_hit == 0) & (miq_hit == 1)))
    base_only = int(np.sum((base_hit == 1) & (miq_hit == 0)))
    discordant = miq_only + base_only
    return {
        "n11_both_hit": both_hit,
        "n00_both_miss": both_miss,
        "n01_miq_only": miq_only,
        "n10_baseline_only": base_only,
        "n_discordant": discordant,
        "net_users": miq_only - base_only,
        "pct_discordant": float(discordant / base_hit.size) if base_hit.size else float("nan"),
        "pct_both_miss": float(both_miss / base_hit.size) if base_hit.size else float("nan"),
    }


def load_sequences(path: Path) -> list[list[int]]:
    """File order matches jsonl user_id (0-based). The first column is 1-based."""
    out: list[list[int]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            out.append([int(x) for x in parts[1:]])
    return out


def load_attrs(path: Path) -> dict[int, set[int]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[int, set[int]] = {}
    for key, values in raw.items():
        mapping[int(key)] = {int(v) for v in values}
    return mapping


def unique_ratio(items: list[int]) -> float:
    if not items:
        return float("nan")
    return len(set(items)) / len(items)


def item_repeat_rate(items: list[int]) -> float:
    if len(items) < 2:
        return float("nan")
    seen: set[int] = set()
    repeats = 0
    for item in items:
        if item in seen:
            repeats += 1
        seen.add(item)
    return repeats / (len(items) - 1)


def attr_repeat_rate(items: list[int], attrs: dict[int, set[int]]) -> float:
    if len(items) < 2:
        return float("nan")
    seen: set[int] = set()
    hits = 0
    denom = 0
    for item in items:
        current = attrs.get(item, set())
        if seen:
            denom += 1
            if current and current & seen:
                hits += 1
        seen |= current
    return hits / denom if denom else float("nan")


def attr_entropy(items: list[int], attrs: dict[int, set[int]]) -> float:
    counts: Counter[int] = Counter()
    for item in items:
        counts.update(attrs.get(item, ()))
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    probs = np.fromiter((c / total for c in counts.values()), dtype=np.float64)
    return float(-(probs * np.log2(probs)).sum())


def recency_flags(history: list[int], target: int, attrs: dict[int, set[int]], window: int) -> dict:
    target_attrs = attrs.get(target, set())
    recent = history[-window:] if history else []
    older = history[:-window] if len(history) > window else []
    recent_attrs = set().union(*(attrs.get(item, set()) for item in recent)) if recent else set()
    older_attrs = set().union(*(attrs.get(item, set()) for item in older)) if older else set()
    recent_match = bool(target_attrs and (target_attrs & recent_attrs))
    older_match = bool(target_attrs and (target_attrs & older_attrs))
    return {
        "recent_match": recent_match,
        "older_match": older_match,
        "older_only": (not recent_match) and older_match,
        "no_attr_match": (not recent_match) and (not older_match),
    }


def subgroup_block(diff: np.ndarray, labels: np.ndarray, names: list[str], rng: np.random.Generator) -> dict:
    out = {}
    for gid, name in enumerate(names, start=1):
        mask = labels == gid
        d = diff[mask]
        stats = delta_stats(d)
        stats["exploratory_perm_p"] = perm_p(d, rng)
        stats["n"] = int(mask.sum())
        out[name] = stats
    return out


def analyse_pair(spec: dict, rng: np.random.Generator) -> dict:
    base_map = load_records(spec["baseline"])
    miq_map = load_records(spec["miq"])
    if set(base_map) != set(miq_map):
        raise ValueError(f"user mismatch: {spec['dataset']}")
    user_ids = sorted(base_map)
    baseline = [base_map[u] for u in user_ids]
    treatment = [miq_map[u] for u in user_ids]
    for left, right in zip(baseline, treatment):
        if left["target_item"] != right["target_item"]:
            raise ValueError(f"target mismatch user {left['user_id']}")

    seqs = load_sequences(spec["seq"])
    if len(seqs) != len(user_ids):
        raise ValueError(f"{spec['dataset']}: {len(seqs)} sequences vs {len(user_ids)} jsonl users")
    attrs = load_attrs(spec["attr"])
    train_counts: Counter[int] = Counter()
    for items in seqs:
        train_counts.update(items[:-2] if len(items) > 2 else items)

    lengths = np.asarray([rec["seq_length"] for rec in baseline], dtype=np.float64)
    targets = np.asarray([rec["target_item"] for rec in baseline], dtype=np.int64)
    ranks_b = np.asarray([rec["rank"] for rec in baseline], dtype=np.float64)
    ranks_m = np.asarray([rec["rank"] for rec in treatment], dtype=np.float64)
    d_rank = ranks_m - ranks_b

    metrics = {}
    for metric in ("hit@10", "ndcg@10", "mrr"):
        b = metric_values(baseline, metric)
        t = metric_values(treatment, metric)
        diff = t - b
        stats = delta_stats(diff)
        perm = paired_permutation_test(baseline, treatment, metric, PERM_ITERS, rng)
        stats["permutation_p"] = perm["permutation_p_two_sided"]
        stats["baseline_mean"] = float(b.mean())
        stats["miq_mean"] = float(t.mean())
        metrics[metric] = {"diff": diff, "stats": stats}

    hit_b = metric_values(baseline, "hit@10")
    hit_m = metric_values(treatment, "hit@10")
    contingency = hit_table(hit_b, hit_m)
    both_miss = (hit_b == 0) & (hit_m == 0)
    rank_both_miss = delta_stats(d_rank[both_miss])
    rank_both_miss["mean_baseline_rank"] = float(ranks_b[both_miss].mean()) if both_miss.any() else float("nan")
    rank_both_miss["mean_miq_rank"] = float(ranks_m[both_miss].mean()) if both_miss.any() else float("nan")

    unique_ratios = []
    item_repeats = []
    attr_repeats = []
    entropies = []
    recent = []
    older_only = []
    no_match = []
    pops = []
    for rec in baseline:
        uid = rec["user_id"]
        items = seqs[uid]
        history = items[:-1]
        target = items[-1]
        if int(rec["seq_length"]) != len(history) or int(rec["target_item"]) != int(target):
            raise ValueError(
                f"{spec['dataset']} user {uid}: jsonl seq/target "
                f"{rec['seq_length']}/{rec['target_item']} vs file {len(history)}/{target}"
            )
        unique_ratios.append(unique_ratio(history))
        item_repeats.append(item_repeat_rate(history))
        attr_repeats.append(attr_repeat_rate(history, attrs))
        entropies.append(attr_entropy(history, attrs))
        flags = recency_flags(history, target, attrs, RECENT_W)
        recent.append(flags["recent_match"])
        older_only.append(flags["older_only"])
        no_match.append(flags["no_attr_match"])
        pops.append(train_counts.get(int(rec["target_item"]), 0))

    unique_arr = np.asarray(unique_ratios, dtype=np.float64)
    item_rep = np.asarray(item_repeats, dtype=np.float64)
    attr_rep = np.asarray(attr_repeats, dtype=np.float64)
    ent_arr = np.asarray(entropies, dtype=np.float64)
    pop_arr = np.asarray(pops, dtype=np.float64)
    log_pop = np.log1p(pop_arr)

    length_ids, length_cuts = tertile_ids(lengths)
    entropy_ok = np.isfinite(ent_arr)
    entropy_ids = np.zeros(ent_arr.size, dtype=np.int32)
    entropy_cuts = [float("nan"), float("nan")]
    if entropy_ok.sum() >= 3:
        entropy_ids[entropy_ok], entropy_cuts = tertile_ids(ent_arr[entropy_ok])
    pop_ids, pop_cuts = tertile_ids(log_pop)

    d_ndcg = metrics["ndcg@10"]["diff"]
    d_hit = metrics["hit@10"]["diff"]
    length_ndcg = subgroup_block(d_ndcg, length_ids, ["short", "medium", "long"], rng)
    length_hit = subgroup_block(d_hit, length_ids, ["short", "medium", "long"], rng)
    entropy_ndcg = subgroup_block(d_ndcg[entropy_ok], entropy_ids[entropy_ok], ["low", "mid", "high"], rng) if entropy_ok.any() else {}
    pop_ndcg = subgroup_block(d_ndcg, pop_ids, ["tail", "mid", "head"], rng)
    pop_hit = subgroup_block(d_hit, pop_ids, ["tail", "mid", "head"], rng)

    length_ranges = {}
    for gid, name in enumerate(["short", "medium", "long"], start=1):
        mask = length_ids == gid
        length_ranges[name] = {
            "n": int(mask.sum()),
            "min": int(lengths[mask].min()) if mask.any() else None,
            "max": int(lengths[mask].max()) if mask.any() else None,
            "mean": float(lengths[mask].mean()) if mask.any() else float("nan"),
        }
        length_ndcg[name]["length_range"] = length_ranges[name]

    dataset_structure = {
        "n_users": len(user_ids),
        "history_length_mean": float(lengths.mean()),
        "history_length_median": float(np.median(lengths)),
        "history_length_p25": float(np.quantile(lengths, 0.25)),
        "history_length_p75": float(np.quantile(lengths, 0.75)),
        "pct_length_le5": float(np.mean(lengths <= 5)),
        "pct_length_ge20": float(np.mean(lengths >= 20)),
        "unique_item_ratio_mean": float(np.nanmean(unique_arr)),
        "item_repeat_rate_mean": float(np.nanmean(item_rep)),
        "attribute_repeat_rate_mean": float(np.nanmean(attr_rep)),
        "attribute_repeat_rate_median": float(np.nanmedian(attr_rep)),
        "attribute_entropy_mean": float(np.nanmean(ent_arr)),
        "attribute_entropy_median": float(np.nanmedian(ent_arr)),
        "target_train_pop_median": float(np.median(pop_arr)),
        "target_train_pop_mean": float(pop_arr.mean()),
        "pct_target_pop_le1": float(np.mean(pop_arr <= 1)),
        "pct_recent_attr_match_w3": float(np.mean(recent)),
        "pct_older_only_attr_match_w3": float(np.mean(older_only)),
        "pct_no_attr_match_w3": float(np.mean(no_match)),
        "length_tertile_cuts": length_cuts,
        "pop_log1p_tertile_cuts": pop_cuts,
        "entropy_tertile_cuts": entropy_cuts,
    }

    payload = {
        "dataset": spec["dataset"],
        "miq_name": spec["miq_name"],
        "role": spec["role"],
        "n": len(user_ids),
        "metrics": {name: block["stats"] for name, block in metrics.items()},
        "hit@10_contingency": contingency,
        "rank_delta": delta_stats(d_rank),
        "rank_delta_both_hit10_miss": rank_both_miss,
        "structure": dataset_structure,
        "length_tertiles": {"ndcg@10": length_ndcg, "hit@10": length_hit},
        "entropy_tertiles_ndcg@10": entropy_ndcg,
        "popularity_tertiles": {"ndcg@10": pop_ndcg, "hit@10": pop_hit},
        "_plot": {
            "ndcg_diff": d_ndcg.tolist(),
            "hit_diff": d_hit.tolist(),
        },
    }
    return payload


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_ndcg_hist(rows: list[dict]) -> None:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.1), sharex=True)
    for ax, row in zip(axes.ravel(), rows):
        diff = np.asarray(row["_plot"]["ndcg_diff"], dtype=np.float64)
        stats = row["metrics"]["ndcg@10"]
        n_pos = int(np.sum(diff > 0.0))
        n_neg = int(np.sum(diff < 0.0))
        n_zero = int(np.sum(diff == 0.0))
        lo, hi = np.quantile(diff, [0.005, 0.995])
        span = max(0.05, hi - lo)
        bins = np.linspace(lo - 0.05 * span, hi + 0.05 * span, 41)
        counts, edges, patches = ax.hist(
            diff, bins=bins, color="#0072B2", alpha=0.85, edgecolor="white", linewidth=0.3
        )
        for patch, left, right in zip(patches, edges[:-1], edges[1:]):
            mid = 0.5 * (left + right)
            if mid < 0:
                patch.set_facecolor("#D55E00")
            elif mid > 0:
                patch.set_facecolor("#009E73")
            else:
                patch.set_facecolor("#BBBBBB")
        ax.axvline(0.0, color="#333333", lw=0.9)
        ax.axvline(stats["mean"], color="#0072B2", lw=1.2, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)
        ax.set_title(
            f"{row['dataset']} q1 vs {row['miq_name']}\n"
            rf"mean $\Delta$={stats['mean']:+.4f}; "
            rf"$n_+$={n_pos}, $n_0$={n_zero}, $n_-$={n_neg}"
        )
        ax.grid(True, axis="y", alpha=0.25, lw=0.5, which="both")
        ax.set_axisbelow(True)
    axes[1, 0].set_xlabel(r"$\Delta$ NDCG@10 (Windowed MIQ $-$ q1)")
    axes[1, 1].set_xlabel(r"$\Delta$ NDCG@10 (Windowed MIQ $-$ q1)")
    axes[0, 0].set_ylabel("Users (log scale)")
    axes[1, 0].set_ylabel("Users (log scale)")
    fig.tight_layout()
    THESIS.mkdir(parents=True, exist_ok=True)
    fig.savefig(THESIS / "unstarred_delta_ndcg10.pdf")
    fig.savefig(THESIS / "unstarred_delta_ndcg10.png")
    plt.close(fig)


def plot_hit_stack(rows: list[dict]) -> None:
    style()
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    labels = [row["dataset"].replace(" Long-20", " L20").replace(" Long-10", " L10") for row in rows]
    n00 = np.array([row["hit@10_contingency"]["pct_both_miss"] for row in rows])
    n11 = np.array([row["hit@10_contingency"]["n11_both_hit"] / row["n"] for row in rows])
    n01 = np.array([row["hit@10_contingency"]["n01_miq_only"] / row["n"] for row in rows])
    n10 = np.array([row["hit@10_contingency"]["n10_baseline_only"] / row["n"] for row in rows])
    xs = np.arange(len(rows))
    w = 0.58
    edge = dict(edgecolor="white", linewidth=0.6)
    ax.bar(xs, n00, w, color="#D9D9D9", label="Both miss", **edge)
    ax.bar(xs, n11, w, bottom=n00, color="#0072B2", label="Both hit", **edge)
    ax.bar(xs, n01, w, bottom=n00 + n11, color="#009E73", label="MIQ only", **edge)
    ax.bar(xs, n10, w, bottom=n00 + n11 + n01, color="#D55E00", label="q1 only", **edge)
    tick_labels = []
    for i, row in enumerate(rows):
        c = row["hit@10_contingency"]
        tick_labels.append(f"{labels[i]}\n$+${c['n01_miq_only']} / $-${c['n10_baseline_only']}")
        if n11[i] >= 0.10:
            ax.text(
                xs[i],
                n00[i] + 0.5 * n11[i],
                f"{100.0 * n11[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=7.5,
                fontweight="bold",
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Share of test users")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.20),
        handlelength=1.1,
        columnspacing=1.3,
        fontsize=8.0,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.84, bottom=0.20)
    fig.savefig(THESIS / "unstarred_hit10_contingency.pdf")
    fig.savefig(THESIS / "unstarred_hit10_contingency.png")
    plt.close(fig)


def drop_plot(row: dict) -> dict:
    clean = dict(row)
    clean.pop("_plot", None)
    return clean


def main() -> None:
    rng = np.random.default_rng(PERM_SEED)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    rows = [analyse_pair(spec, rng) for spec in PAIRS]
    plot_ndcg_hist(rows)
    plot_hit_stack(rows)
    payload = {
        "note": (
            "Post-hoc diagnostic of unstarred Beauty/Toys S3 full-sort lifts. "
            "Overall permutation p uses the registered sign-flip test. "
            "Subgroup p-values are uncorrected and not used for ranking-table stars."
        ),
        "pairs": [drop_plot(row) for row in rows],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON}")
    for row in rows:
        h = row["metrics"]["hit@10"]
        n = row["metrics"]["ndcg@10"]
        c = row["hit@10_contingency"]
        print(
            f"{row['dataset']:18s} n={row['n']:4d}  "
            f"ΔH10={h['mean']:+.5f} p={h['permutation_p']:.4f}  "
            f"p+={h['pct_pos']:.3f} p0={h['pct_zero']:.3f} p-={h['pct_neg']:.3f}  "
            f"n01={c['n01_miq_only']} n10={c['n10_baseline_only']}  "
            f"ΔN10={n['mean']:+.5f} p={n['permutation_p']:.4f} p0={n['pct_zero']:.3f}"
        )


def plot_from_jsonl() -> None:
    """Redraw Figure 6.2/6.3 without rerunning permutation tests."""
    rows = []
    for spec in PAIRS:
        base = load_records(spec["baseline"])
        miq = load_records(spec["miq"])
        user_ids = sorted(base)
        base_rows = [base[u] for u in user_ids]
        miq_rows = [miq[u] for u in user_ids]
        d_ndcg = metric_values(miq_rows, "ndcg@10") - metric_values(base_rows, "ndcg@10")
        d_hit = metric_values(miq_rows, "hit@10") - metric_values(base_rows, "hit@10")
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        cached = next(p for p in payload["pairs"] if p["dataset"] == spec["dataset"])
        cached = dict(cached)
        cached["_plot"] = {"ndcg_diff": d_ndcg.tolist(), "hit_diff": d_hit.tolist()}
        rows.append(cached)
    plot_ndcg_hist(rows)
    plot_hit_stack(rows)
    print("rewrote unstarred_delta_ndcg10 and unstarred_hit10_contingency")


if __name__ == "__main__":
    import sys

    if "--plot-only" in sys.argv:
        plot_from_jsonl()
    else:
        main()
