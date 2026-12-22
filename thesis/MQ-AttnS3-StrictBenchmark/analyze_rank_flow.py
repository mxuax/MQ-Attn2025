"""Symmetric rank-flow decomposition for HIT@10 (CPU, existing jsonl).

Ranks in the jsonl files are 0-based. This script converts to 1-based
positions so bins match the thesis: 1-5, 6-10, 11-20, 21-49, >=50.
HIT@10 iff 1-based rank <= 10.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paired_bootstrap import load_records

ROOT = Path(__file__).resolve().parent
THESIS = ROOT.parent / "Template" / "figures"
OUT = ROOT / "output" / "diagnostics" / "rank_flow.json"

BIN_NAMES = ("1-5", "6-10", "11-20", "21-49", ">=50")
BIN_EDGES = (1, 6, 11, 21, 50, 10_000_000)

PAIRS = [
    {
        "dataset": "LastFM",
        "miq_name": "q5",
        "baseline": ROOT / "output" / "strict_matched_v1" / "LastFM" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
    },
    {
        "dataset": "Sports Long-20",
        "miq_name": "q3",
        "baseline": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "windowed_q3-h128-seed42" / "test_full_sort_per_user.jsonl",
    },
    {
        "dataset": "Beauty Long-20",
        "miq_name": "q5",
        "baseline": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "windowed_q5-h128-seed42" / "test_full_sort_per_user.jsonl",
    },
    {
        "dataset": "Toys Long-10",
        "miq_name": "q3",
        "baseline": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "miq": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "windowed_q3-h128-seed42" / "test_full_sort_per_user.jsonl",
    },
]


def one_based(record: dict) -> int:
    return int(record["rank"]) + 1


def bin_index(rank: int) -> int:
    for i, (lo, hi) in enumerate(zip(BIN_EDGES, BIN_EDGES[1:])):
        if lo <= rank < hi:
            return i
    return len(BIN_NAMES) - 1


def median_pair(q1: np.ndarray, miq: np.ndarray) -> str:
    if q1.size == 0:
        return "n/a"
    return f"{float(np.median(q1)):.1f}->{float(np.median(miq)):.1f}"


def analyse(spec: dict) -> dict:
    q1_map = load_records(spec["baseline"])
    miq_map = load_records(spec["miq"])
    uids = sorted(q1_map)
    q1 = np.array([one_based(q1_map[u]) for u in uids])
    miq = np.array([one_based(miq_map[u]) for u in uids])
    n = q1.size
    hit0 = q1 <= 10
    hit1 = miq <= 10
    win = (~hit0) & hit1
    loss = hit0 & (~hit1)
    delta_hit = float(hit1.mean() - hit0.mean())
    net_users = int(win.sum() - loss.sum())
    if abs(net_users / n - delta_hit) > 1e-12:
        raise ValueError("HIT identity failed")

    matrix = np.zeros((len(BIN_NAMES), len(BIN_NAMES)), dtype=int)
    for a, b in zip(q1, miq):
        matrix[bin_index(int(a)), bin_index(int(b))] += 1

    boundary_rescue = win & (q1 >= 11) & (q1 <= 20)
    intermediate_rescue = win & (q1 >= 21) & (q1 <= 49)
    deep_rescue = win & (q1 >= 50)
    boundary_fall = loss & (miq >= 11) & (miq <= 20)
    intermediate_fall = loss & (miq >= 21) & (miq <= 49)
    deep_fall = loss & (miq >= 50)
    if int(boundary_rescue.sum() + intermediate_rescue.sum() + deep_rescue.sum()) != int(win.sum()):
        raise ValueError("rescue partition failed")
    if int(boundary_fall.sum() + intermediate_fall.sum() + deep_fall.sum()) != int(loss.sum()):
        raise ValueError("fall partition failed")

    flows = {
        "boundary": {
            "rescue": int(boundary_rescue.sum()),
            "fall": int(boundary_fall.sum()),
        },
        "intermediate": {
            "rescue": int(intermediate_rescue.sum()),
            "fall": int(intermediate_fall.sum()),
        },
        "deep": {
            "rescue": int(deep_rescue.sum()),
            "fall": int(deep_fall.sum()),
        },
    }
    for name, block in flows.items():
        block["net"] = block["rescue"] - block["fall"]
    total_net = sum(block["net"] for block in flows.values())
    if total_net != net_users:
        raise ValueError("net identity failed")

    discordant = win | loss
    abs_delta = np.abs(q1.astype(np.float64) - miq.astype(np.float64))
    sensitivity = {}
    for window in (15, 20, 25):
        local_rescue = win & (q1 >= 11) & (q1 <= window)
        local_fall = loss & (miq >= 11) & (miq <= window)
        other_rescue = int(win.sum() - local_rescue.sum())
        other_fall = int(loss.sum() - local_fall.sum())
        sensitivity[f"local_11_to_{window}"] = {
            "rescue": int(local_rescue.sum()),
            "fall": int(local_fall.sum()),
            "net_local": int(local_rescue.sum() - local_fall.sum()),
            "net_outside_local": other_rescue - other_fall,
            "share_of_discordant": float((local_rescue.sum() + local_fall.sum()) / discordant.sum()) if discordant.any() else float("nan"),
        }
    both_in_6_20 = discordant & (np.minimum(q1, miq) >= 6) & (np.maximum(q1, miq) <= 20)
    sensitivity["both_ranks_in_6_20"] = {
        "n": int(both_in_6_20.sum()),
        "share_of_discordant": float(both_in_6_20.sum() / discordant.sum()) if discordant.any() else float("nan"),
    }

    return {
        "dataset": spec["dataset"],
        "miq_name": spec["miq_name"],
        "n": n,
        "hit_q1": float(hit0.mean()),
        "hit_miq": float(hit1.mean()),
        "delta_hit@10": delta_hit,
        "n_win": int(win.sum()),
        "n_loss": int(loss.sum()),
        "net_users": net_users,
        "bin_names": list(BIN_NAMES),
        "matrix": matrix.tolist(),
        "matrix_row_from_q1": True,
        "flows": flows,
        "median_abs_delta_discordant": float(np.median(abs_delta[discordant])) if discordant.any() else float("nan"),
        "median_win": median_pair(q1[win], miq[win]),
        "median_loss": median_pair(q1[loss], miq[loss]),
        "sensitivity": sensitivity,
        "pct_rank_improved": float(np.mean(miq < q1)),
        "pct_rank_worsened": float(np.mean(miq > q1)),
    }


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_matrices(rows: list[dict]) -> None:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.4))
    vmax = max(int(np.max(np.asarray(row["matrix"]))) for row in rows)
    image = None
    for ax, row in zip(axes.ravel(), rows):
        mat = np.asarray(row["matrix"], dtype=float)
        image = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(BIN_NAMES)))
        ax.set_yticks(range(len(BIN_NAMES)))
        ax.set_xticklabels(BIN_NAMES, rotation=40, ha="right")
        ax.set_yticklabels(BIN_NAMES)
        ax.set_xlabel("MIQ rank bin")
        ax.set_ylabel("q1 rank bin")
        ax.set_title(f"{row['dataset']} {row['miq_name']}")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", fontsize=6.5)
        ax.axhline(1.5, color="#D55E00", lw=0.8, ls="--")
        ax.axvline(1.5, color="#D55E00", lw=0.8, ls="--")
    fig.subplots_adjust(right=0.88, hspace=0.42, wspace=0.32)
    cax = fig.add_axes([0.90, 0.18, 0.02, 0.64])
    fig.colorbar(image, cax=cax)
    fig.savefig(THESIS / "rank_flow_matrices.pdf")
    fig.savefig(THESIS / "rank_flow_matrices.png")
    plt.close(fig)


def plot_nets(rows: list[dict]) -> None:
    style()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    labels = [row["dataset"].replace(" Long-20", " L20").replace(" Long-10", " L10") for row in rows]
    xs = np.arange(len(rows))
    width = 0.24
    bands = (
        ("boundary", "#0072B2", "Boundary 11–20"),
        ("intermediate", "#E69F00", "Intermediate 21–49"),
        ("deep", "#009E73", r"Deep $\geq 50$"),
    )
    for i, (key, color, name) in enumerate(bands):
        vals = [row["flows"][key]["net"] for row in rows]
        ax.bar(xs + (i - 1) * width, vals, width, color=color, label=name)
    ax.axhline(0.0, color="#666666", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Net HIT@10 users (rescue $-$ fall)")
    ax.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(THESIS / "rank_flow_nets.pdf")
    fig.savefig(THESIS / "rank_flow_nets.png")
    plt.close(fig)


def main() -> None:
    THESIS.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [analyse(spec) for spec in PAIRS]
    plot_matrices(rows)
    plot_nets(rows)
    payload = {
        "rank_convention": "1-based; jsonl rank is 0-based and was incremented by 1",
        "hit@10": "1-based rank <= 10",
        "identity": "delta_HIT@10 = (boundary.net + intermediate.net + deep.net) / n",
        "pairs": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for row in rows:
        f = row["flows"]
        print(
            f"{row['dataset']:18s} win/loss={row['n_win']}/{row['n_loss']} net={row['net_users']:+d}  "
            f"B {f['boundary']['rescue']}/{f['boundary']['fall']} net={f['boundary']['net']:+d}  "
            f"I {f['intermediate']['rescue']}/{f['intermediate']['fall']} net={f['intermediate']['net']:+d}  "
            f"D {f['deep']['rescue']}/{f['deep']['fall']} net={f['deep']['net']:+d}  "
            f"check ΔH={row['delta_hit@10']:.6f} vs {row['net_users']/row['n']:.6f}"
        )


if __name__ == "__main__":
    main()
