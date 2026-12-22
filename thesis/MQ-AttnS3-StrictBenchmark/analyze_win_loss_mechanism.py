"""Win-vs-loss mechanism diagnostic for unstarred Beauty/Toys lifts.

CPU-only. No new training. Timestamps are absent from registered sequence
files, so Hypothesis C (gap/tie) is not scored. Subgroup tests are
exploratory and uncorrected.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from paired_bootstrap import load_records

ROOT = Path(__file__).resolve().parent
THESIS = ROOT.parent / "Template" / "figures"
OUT_JSON = ROOT / "output" / "diagnostics" / "win_loss_mechanism.json"
SEED = 20260822
BOOT_ITERS = 5_000
RECENT_W = 3
RANK_BINS = ((0, 4), (5, 9), (10, 19), (20, 49), (50, 10_000_000))
RANK_NAMES = ("1-5", "6-10", "11-20", "21-50", ">50")

PAIRS = [
    {
        "dataset": "LastFM",
        "miq_name": "q5",
        "role": "starred_control",
        "n_queries": 5,
        "baseline": ROOT / "output" / "strict_matched_v1" / "LastFM" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
        "seq": ROOT.parent / "MQ-AttnS3" / "data" / "LastFM.txt",
        "attr": ROOT.parent / "MQ-AttnS3" / "data" / "LastFM_item2attributes.json",
        "ckpt": ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q5-h128-seed42" / "best.pt",
    },
    {
        "dataset": "Sports Long-20",
        "miq_name": "q3",
        "role": "starred_control",
        "n_queries": 3,
        "baseline": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "windowed_q3-h128-seed42" / "test_full_sort_per_user.jsonl",
        "seq": ROOT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core.txt",
        "attr": ROOT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core_item2attributes.json",
        "ckpt": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "windowed_q3-h128-seed42" / "best.pt",
    },
    {
        "dataset": "Beauty Long-20",
        "miq_name": "q5",
        "role": "unstarred",
        "n_queries": 5,
        "baseline": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
        "seq": ROOT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core.txt",
        "attr": ROOT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core_item2attributes.json",
        "ckpt": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "windowed_q5-h128-seed42" / "best.pt",
    },
    {
        "dataset": "Toys Long-10",
        "miq_name": "q3",
        "role": "unstarred",
        "n_queries": 3,
        "baseline": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "windowed_q3-h128-seed42" / "test_full_sort_per_user.jsonl",
        "seq": ROOT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core.txt",
        "attr": ROOT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core_item2attributes.json",
        "ckpt": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "windowed_q3-h128-seed42" / "best.pt",
    },
]


def load_sequences(path: Path) -> list[list[int]]:
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            out.append([int(x) for x in parts[1:]])
    return out


def load_attrs(path: Path) -> dict[int, set[int]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): {int(v) for v in values} for key, values in raw.items()}


def jaccard(left: set[int], right: set[int]) -> float:
    if not left and not right:
        return float("nan")
    union = left | right
    return len(left & right) / len(union) if union else float("nan")


def weighted_jaccard(left: set[int], right: set[int], idf: dict[int, float]) -> float:
    union = left | right
    if not union:
        return float("nan")
    num = sum(idf.get(a, 0.0) for a in (left & right))
    den = sum(idf.get(a, 0.0) for a in union)
    return num / den if den else 0.0


def max_sim(target: set[int], items: list[int], attrs: dict[int, set[int]], idf: dict[int, float] | None) -> float:
    if not items:
        return float("nan")
    scores = []
    for item in items:
        other = attrs.get(item, set())
        scores.append(weighted_jaccard(target, other, idf) if idf is not None else jaccard(target, other))
    finite = [s for s in scores if np.isfinite(s)]
    return float(max(finite)) if finite else float("nan")


def cosine_max(target_vec: np.ndarray, item_ids: list[int], table: np.ndarray) -> float:
    if not item_ids:
        return float("nan")
    rows = []
    for item in item_ids:
        if 1 <= item < table.shape[0]:
            rows.append(table[item])
    if not rows:
        return float("nan")
    mat = np.stack(rows, axis=0)
    tnorm = np.linalg.norm(target_vec) + 1e-8
    nn = np.linalg.norm(mat, axis=1) + 1e-8
    return float(np.max((mat @ target_vec) / (nn * tnorm)))


def mean_ci(values: np.ndarray, rng: np.random.Generator) -> dict:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    observed = float(values.mean())
    if values.size == 1:
        return {"n": 1, "mean": observed, "ci95_low": observed, "ci95_high": observed}
    draws = rng.choice(values, size=(BOOT_ITERS, values.size), replace=True).mean(axis=1)
    return {
        "n": int(values.size),
        "mean": observed,
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def mean_diff(win: np.ndarray, loss: np.ndarray, rng: np.random.Generator) -> dict:
    win = win[np.isfinite(win)]
    loss = loss[np.isfinite(loss)]
    if win.size == 0 or loss.size == 0:
        return {
            "n_win": int(win.size),
            "n_loss": int(loss.size),
            "diff_win_minus_loss": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "perm_p": float("nan"),
        }
    observed = float(win.mean() - loss.mean())
    diffs = np.empty(BOOT_ITERS, dtype=np.float64)
    for i in range(BOOT_ITERS):
        diffs[i] = rng.choice(win, size=win.size, replace=True).mean() - rng.choice(loss, size=loss.size, replace=True).mean()
    pooled = np.concatenate([win, loss])
    n_win = win.size
    count = 0
    for _ in range(BOOT_ITERS):
        rng.shuffle(pooled)
        perm = pooled[:n_win].mean() - pooled[n_win:].mean()
        if abs(perm) >= abs(observed):
            count += 1
    return {
        "n_win": int(win.size),
        "n_loss": int(loss.size),
        "diff_win_minus_loss": observed,
        "ci95_low": float(np.quantile(diffs, 0.025)),
        "ci95_high": float(np.quantile(diffs, 0.975)),
        "perm_p": float((1 + count) / (1 + BOOT_ITERS)),
    }


def rank_bin(rank: int) -> str:
    for (lo, hi), name in zip(RANK_BINS, RANK_NAMES):
        if lo <= rank <= hi:
            return name
    return ">50"


def attribute_catalogue(attrs: dict[int, set[int]], n_items: int) -> dict:
    df = Counter()
    sizes = []
    for item in range(1, n_items + 1):
        bag = attrs.get(item, set())
        sizes.append(len(bag))
        df.update(bag)
    total = sum(df.values())
    probs = np.fromiter((c / total for c in df.values()), dtype=np.float64) if total else np.array([1.0])
    entropy = float(-(probs * np.log2(probs + 1e-12)).sum())
    top_count = df.most_common(1)[0][1] if df else 0
    idf = {attr: float(np.log((n_items + 1) / (count + 1))) for attr, count in df.items()}
    return {
        "n_items": n_items,
        "n_attributes": len(df),
        "mean_attrs_per_item": float(np.mean(sizes)) if sizes else float("nan"),
        "median_attrs_per_item": float(np.median(sizes)) if sizes else float("nan"),
        "attr_entropy_bits": entropy,
        "top_attr_item_coverage": float(top_count / n_items) if n_items else float("nan"),
        "idf": idf,
    }


def load_embeddings(path: Path) -> np.ndarray:
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "item_embeddings.weight" in state:
        weight = state["item_embeddings.weight"]
    elif isinstance(state, dict) and "state_dict" in state:
        weight = state["state_dict"]["item_embeddings.weight"]
    else:
        weight = state["item_embeddings.weight"]
    return weight.detach().cpu().numpy()


def analyse_pair(spec: dict, rng: np.random.Generator) -> dict:
    base_map = load_records(spec["baseline"])
    miq_map = load_records(spec["miq"])
    user_ids = sorted(base_map)
    seqs = load_sequences(spec["seq"])
    attrs = load_attrs(spec["attr"])
    if len(seqs) != len(user_ids):
        raise ValueError(f"{spec['dataset']}: sequence/jsonl size mismatch")
    n_items = max(max(seq) for seq in seqs)
    catalogue = attribute_catalogue(attrs, n_items)
    idf = catalogue["idf"]
    embeddings = load_embeddings(spec["ckpt"])
    train_counts = Counter()
    for items in seqs:
        train_counts.update(items[:-2] if len(items) > 2 else items)

    rows = []
    for uid in user_ids:
        history = seqs[uid][:-1]
        target = seqs[uid][-1]
        q1 = base_map[uid]
        miq = miq_map[uid]
        if int(q1["target_item"]) != target or int(miq["target_item"]) != target:
            raise ValueError(f"{spec['dataset']} user {uid} target mismatch")
        r0, r1 = int(q1["rank"]), int(miq["rank"])
        hit0, hit1 = int(r0 < 10), int(r1 < 10)
        recent = history[-RECENT_W:]
        older = history[:-RECENT_W]
        last = history[-1:] if history else []
        extra_window = history[-spec["n_queries"] : -1] if len(history) > 1 else []
        t_attr = attrs.get(target, set())
        t_vec = embeddings[target] if 0 <= target < embeddings.shape[0] else None
        rec = {
            "user_id": uid,
            "length": len(history),
            "rank_q1": r0,
            "rank_miq": r1,
            "delta_rank": r0 - r1,
            "hit_q1": hit0,
            "hit_miq": hit1,
            "win": int(hit0 == 0 and hit1 == 1),
            "loss": int(hit0 == 1 and hit1 == 0),
            "q1_bin": rank_bin(r0),
            "pop": int(train_counts.get(target, 0)),
            "s_recent": max_sim(t_attr, recent, attrs, None),
            "s_old": max_sim(t_attr, older, attrs, None),
            "s_last": max_sim(t_attr, last, attrs, None),
            "s_extra_window": max_sim(t_attr, extra_window, attrs, None),
            "s_recent_idf": max_sim(t_attr, recent, attrs, idf),
            "s_old_idf": max_sim(t_attr, older, attrs, idf),
            "s_last_idf": max_sim(t_attr, last, attrs, idf),
            "s_extra_idf": max_sim(t_attr, extra_window, attrs, idf),
            "n_recent_overlap": int(sum(1 for item in recent if attrs.get(item, set()) & t_attr)),
            "n_old_overlap": int(sum(1 for item in older if attrs.get(item, set()) & t_attr)),
        }
        rec["d_idf"] = rec["s_old_idf"] - rec["s_recent_idf"] if np.isfinite(rec["s_old_idf"]) and np.isfinite(rec["s_recent_idf"]) else float("nan")
        rec["d_last_idf"] = rec["s_old_idf"] - rec["s_last_idf"] if np.isfinite(rec["s_old_idf"]) and np.isfinite(rec["s_last_idf"]) else float("nan")
        rec["d_extra_idf"] = rec["s_extra_idf"] - rec["s_last_idf"] if np.isfinite(rec["s_extra_idf"]) and np.isfinite(rec["s_last_idf"]) else float("nan")
        if t_vec is not None:
            rec["c_recent"] = cosine_max(t_vec, recent, embeddings)
            rec["c_old"] = cosine_max(t_vec, older, embeddings)
            rec["c_last"] = cosine_max(t_vec, last, embeddings)
            rec["c_extra"] = cosine_max(t_vec, extra_window, embeddings)
            rec["d_cos"] = rec["c_old"] - rec["c_recent"] if np.isfinite(rec["c_old"]) and np.isfinite(rec["c_recent"]) else float("nan")
            rec["d_cos_last"] = rec["c_old"] - rec["c_last"] if np.isfinite(rec["c_old"]) and np.isfinite(rec["c_last"]) else float("nan")
        else:
            rec["c_recent"] = rec["c_old"] = rec["c_last"] = rec["c_extra"] = rec["d_cos"] = rec["d_cos_last"] = float("nan")
        rows.append(rec)

    arr = {key: np.asarray([row[key] for row in rows], dtype=np.float64) for key in rows[0] if key != "q1_bin"}
    win = arr["win"] == 1
    loss = arr["loss"] == 1
    discordant = win | loss
    both_miss = (arr["hit_q1"] == 0) & (arr["hit_miq"] == 0)
    both_hit = (arr["hit_q1"] == 1) & (arr["hit_miq"] == 1)
    delta = arr["delta_rank"]
    r0, r1 = arr["rank_q1"], arr["rank_miq"]
    boundary = discordant & (np.minimum(r0, r1) >= 5) & (np.maximum(r0, r1) <= 19)
    deep_win = win & (r0 >= 50)
    deep_loss = loss & (r1 >= 50)

    transitions = {
        "n": int(len(rows)),
        "n_win": int(win.sum()),
        "n_loss": int(loss.sum()),
        "n_discordant": int(discordant.sum()),
        "n_both_hit": int(both_hit.sum()),
        "n_both_miss": int(both_miss.sum()),
        "both_miss_improve": int((both_miss & (delta > 0)).sum()),
        "both_miss_worsen": int((both_miss & (delta < 0)).sum()),
        "both_hit_improve": int((both_hit & (delta > 0)).sum()),
        "both_hit_worsen": int((both_hit & (delta < 0)).sum()),
        "pct_rank_improved": float(np.mean(delta > 0)),
        "pct_rank_worsened": float(np.mean(delta < 0)),
        "median_delta_rank": float(np.median(delta)),
        "mean_delta_rank": float(delta.mean()),
        "median_abs_delta_all": float(np.median(np.abs(delta))),
        "median_abs_delta_discordant": float(np.median(np.abs(delta[discordant]))) if discordant.any() else float("nan"),
        "median_abs_delta_win": float(np.median(np.abs(delta[win]))) if win.any() else float("nan"),
        "median_abs_delta_loss": float(np.median(np.abs(delta[loss]))) if loss.any() else float("nan"),
        "n_boundary_flips_ranks_6_to_20": int(boundary.sum()),
        "pct_discordant_that_are_boundary": float(boundary.sum() / discordant.sum()) if discordant.any() else float("nan"),
        "n_deep_win_q1_rank_ge50": int(deep_win.sum()),
        "n_deep_loss_miq_rank_ge50": int(deep_loss.sum()),
        "median_q1_rank_win": float(np.median(r0[win])) if win.any() else float("nan"),
        "median_q1_rank_loss": float(np.median(r0[loss])) if loss.any() else float("nan"),
        "median_miq_rank_win": float(np.median(r1[win])) if win.any() else float("nan"),
        "median_miq_rank_loss": float(np.median(r1[loss])) if loss.any() else float("nan"),
    }

    all_users = {
        "s_last_idf": mean_ci(arr["s_last_idf"], rng),
        "s_recent_idf": mean_ci(arr["s_recent_idf"], rng),
        "s_old_idf": mean_ci(arr["s_old_idf"], rng),
        "d_idf": mean_ci(arr["d_idf"], rng),
        "d_last_idf": mean_ci(arr["d_last_idf"], rng),
        "c_last": mean_ci(arr["c_last"], rng),
        "d_cos": mean_ci(arr["d_cos"], rng),
        "pct_old_gt_recent_idf": float(np.nanmean(arr["d_idf"] > 0)),
        "pct_last_gt_old_idf": float(np.nanmean(arr["d_last_idf"] < 0)),
    }

    features = [
        "s_last_idf",
        "s_recent_idf",
        "s_old_idf",
        "s_extra_idf",
        "d_idf",
        "d_last_idf",
        "d_extra_idf",
        "c_last",
        "c_recent",
        "c_old",
        "d_cos",
        "d_cos_last",
        "length",
        "pop",
        "rank_q1",
    ]
    win_loss = {}
    for name in features:
        win_loss[name] = {
            "win": mean_ci(arr[name][win], rng),
            "loss": mean_ci(arr[name][loss], rng),
            "contrast": mean_diff(arr[name][win], arr[name][loss], rng),
        }

    matched = {}
    bins = np.array([rank_bin(int(r)) for r in r0])
    for name in RANK_NAMES:
        mask = bins == name
        if not (mask & win).any() or not (mask & loss).any():
            matched[name] = {
                "n_win": int((mask & win).sum()),
                "n_loss": int((mask & loss).sum()),
                "d_idf": None,
                "s_last_idf": None,
                "d_cos": None,
            }
            continue
        matched[name] = {
            "n_win": int((mask & win).sum()),
            "n_loss": int((mask & loss).sum()),
            "d_idf": mean_diff(arr["d_idf"][mask & win], arr["d_idf"][mask & loss], rng),
            "s_last_idf": mean_diff(arr["s_last_idf"][mask & win], arr["s_last_idf"][mask & loss], rng),
            "d_cos": mean_diff(arr["d_cos"][mask & win], arr["d_cos"][mask & loss], rng),
        }

    catalogue.pop("idf")
    return {
        "dataset": spec["dataset"],
        "miq_name": spec["miq_name"],
        "role": spec["role"],
        "attribute_catalogue": catalogue,
        "transitions": transitions,
        "all_users": all_users,
        "win_vs_loss": win_loss,
        "matched_by_q1_rank": matched,
        "_plot": {
            "delta_rank": delta.clip(-400, 400).tolist(),
            "win": win.astype(int).tolist(),
            "loss": loss.astype(int).tolist(),
            "d_idf_win": arr["d_idf"][win].tolist(),
            "d_idf_loss": arr["d_idf"][loss].tolist(),
            "s_last_win": arr["s_last_idf"][win].tolist(),
            "s_last_loss": arr["s_last_idf"][loss].tolist(),
        },
    }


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


def plot_rank_delta(rows: list[dict]) -> None:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.8), sharex=True)
    for ax, row in zip(axes.ravel(), rows):
        delta = np.asarray(row["_plot"]["delta_rank"], dtype=np.float64)
        trans = row["transitions"]
        ax.hist(delta, bins=np.linspace(-200, 200, 41), color="#0072B2", alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(0.0, color="#666666", lw=0.8)
        ax.axvline(trans["mean_delta_rank"], color="#D55E00", lw=1.1, ls="--")
        ax.set_title(
            f"{row['dataset']} q1 vs {row['miq_name']}\n"
            f"rank improved {100*trans['pct_rank_improved']:.1f}%, "
            f"worsened {100*trans['pct_rank_worsened']:.1f}%"
        )
        ax.grid(True, axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
    axes[1, 0].set_xlabel(r"$\Delta$ rank $=r_{\mathrm{q1}}-r_{\mathrm{MIQ}}$ (clipped)")
    axes[1, 1].set_xlabel(r"$\Delta$ rank $=r_{\mathrm{q1}}-r_{\mathrm{MIQ}}$ (clipped)")
    axes[0, 0].set_ylabel("Users")
    axes[1, 0].set_ylabel("Users")
    fig.tight_layout()
    fig.savefig(THESIS / "winloss_delta_rank.pdf")
    fig.savefig(THESIS / "winloss_delta_rank.png")
    plt.close(fig)


def plot_win_loss_bars(rows: list[dict]) -> None:
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85))
    labels = [row["dataset"].replace(" Long-20", " L20").replace(" Long-10", " L10") for row in rows]
    xs = np.arange(len(rows))
    width = 0.36
    for ax, key, ylabel, title in (
        (axes[0], "d_idf", r"mean $D^{\mathrm{IDF}}$", "Older minus recent target affinity"),
        (axes[1], "s_last_idf", r"mean $S_{\mathrm{last}}^{\mathrm{IDF}}$", "Last-item target affinity"),
    ):
        win_means, loss_means, win_err, loss_err = [], [], [], []
        for row in rows:
            block = row["win_vs_loss"][key]
            win_means.append(block["win"]["mean"])
            loss_means.append(block["loss"]["mean"])
            win_err.append(
                (
                    block["win"]["mean"] - block["win"]["ci95_low"],
                    block["win"]["ci95_high"] - block["win"]["mean"],
                )
            )
            loss_err.append(
                (
                    block["loss"]["mean"] - block["loss"]["ci95_low"],
                    block["loss"]["ci95_high"] - block["loss"]["mean"],
                )
            )
        win_yerr = np.clip(np.array(win_err).T, 0, None)
        loss_yerr = np.clip(np.array(loss_err).T, 0, None)
        ax.bar(xs - width / 2, win_means, width, yerr=win_yerr, color="#009E73", label="HIT win", capsize=2)
        ax.bar(xs + width / 2, loss_means, width, yerr=loss_yerr, color="#D55E00", label="HIT loss", capsize=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color="#888888", lw=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(THESIS / "winloss_old_vs_last.pdf")
    fig.savefig(THESIS / "winloss_old_vs_last.png")
    plt.close(fig)


def drop_plot(row: dict) -> dict:
    clean = dict(row)
    clean.pop("_plot", None)
    return clean


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    rows = [analyse_pair(spec, rng) for spec in PAIRS]
    plot_rank_delta(rows)
    plot_win_loss_bars(rows)
    payload = {
        "note": (
            "Win-vs-loss diagnostic on registered S3 seed-42 full-sort jsonl. "
            "D_idf = max IDF-Jaccard(target, older history) minus max IDF-Jaccard(target, last 3 items). "
            "Timestamps are not in the registered sequence files. "
            "Contrasts are exploratory; they are not ranking-table stars. "
            "Item-embedding cosine uses the Windowed MIQ checkpoint embedding table."
        ),
        "pairs": [drop_plot(row) for row in rows],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON}")
    for row in rows:
        t = row["transitions"]
        d = row["win_vs_loss"]["d_idf"]["contrast"]
        last = row["win_vs_loss"]["s_last_idf"]["contrast"]
        print(
            f"{row['dataset']:18s} win/loss={t['n_win']}/{t['n_loss']}  "
            f"boundary={t['n_boundary_flips_ranks_6_to_20']} "
            f"({100*t['pct_discordant_that_are_boundary']:.0f}% of disc.)  "
            f"deep_win={t['n_deep_win_q1_rank_ge50']}  "
            f"med|Δr|_disc={t['median_abs_delta_discordant']:.1f}  "
            f"D_idf win-loss={d['diff_win_minus_loss']:+.4f} p={d['perm_p']:.3f}  "
            f"S_last win-loss={last['diff_win_minus_loss']:+.4f} p={last['perm_p']:.3f}"
        )


if __name__ == "__main__":
    main()
