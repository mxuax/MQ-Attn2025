"""CPU inference probes on HIT-discordant users. Does not use the GPU.

Interventions are inference-only:
- full Windowed MIQ
- repeat-current queries (every slot reads the last item)
- drop query j by zeroing that window source in query_input_ids (dummy slot)

Also records last-layer last-timestep attention overlap and recent mass.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "MQ-AttnS3"
WINDOWED = ROOT.parent / "MQ-AttnS3-WindowedMIQ"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(ROOT)]

from miq_models import WindowedMIQS3RecModel
from noise_protocol import TestHistoryDataset
from paired_bootstrap import load_records
from strict_data import load_strict_splits
from strict_evaluator import candidate_weights, masked_history_indices
from utils import get_item2attribute_json, set_seed

OUT = ROOT / "output" / "diagnostics" / "query_intervention_cpu.json"
DEVICE = torch.device("cpu")
RECENT_W = 3
BATCH = 8

SPECS = [
    {
        "dataset": "LastFM",
        "miq_name": "q5",
        "run": ROOT / "output" / "strict_matched_v1" / "LastFM" / "windowed_q5-h128-seed42",
        "baseline": ROOT / "output" / "strict_matched_v1" / "LastFM" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "data_dir": ROOT.parent / "MQ-AttnS3" / "data",
        "data_name": "LastFM",
    },
    {
        "dataset": "Sports Long-20",
        "miq_name": "q3",
        "run": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "windowed_q3-h128-seed42",
        "baseline": ROOT / "output" / "amazon_sports_long20_2core_s3aligned" / "strict_matched_v1" / "Amazon-Sports-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "data_dir": ROOT / "data" / "amazon_sports_long_20_2core",
        "data_name": "Amazon-Sports-Long-20-2core",
    },
    {
        "dataset": "Beauty Long-20",
        "miq_name": "q5",
        "run": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "windowed_q5-h128-seed42",
        "baseline": ROOT / "output" / "amazon_beauty_long20_2core_s3official" / "strict_matched_v1" / "Amazon-Beauty-Long-20-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "data_dir": ROOT / "data" / "amazon_beauty_long_20_2core",
        "data_name": "Amazon-Beauty-Long-20-2core",
    },
    {
        "dataset": "Toys Long-10",
        "miq_name": "q3",
        "run": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "windowed_q3-h128-seed42",
        "baseline": ROOT / "output" / "amazon_toys_long10_2core_s3aligned" / "strict_matched_v1" / "Amazon-Toys-Long-10-2core" / "q1-h128-seed42" / "test_full_sort_per_user.jsonl",
        "data_dir": ROOT / "data" / "amazon_toys_long_10_2core",
        "data_name": "Amazon-Toys-Long-10-2core",
    },
]


def discordant_users(baseline: Path, miq: Path) -> tuple[list[int], list[int], list[int]]:
    q1 = load_records(baseline)
    windowed = load_records(miq)
    wins, losses, unchanged = [], [], []
    for uid in sorted(q1):
        hit0 = int(q1[uid]["rank"] < 10)
        hit1 = int(windowed[uid]["rank"] < 10)
        if hit0 == 0 and hit1 == 1:
            wins.append(uid)
        elif hit0 == 1 and hit1 == 0:
            losses.append(uid)
        else:
            unchanged.append(uid)
    return wins, losses, unchanged


def load_model(spec: dict) -> tuple[WindowedMIQS3RecModel, list[list[int]], int]:
    cfg = json.loads((spec["run"] / "config.json").read_text(encoding="utf-8"))
    args = Namespace(**cfg)
    args.device = DEVICE
    args.cuda_condition = False
    args.no_cuda = True
    _, raw_sequences, _, max_item = load_strict_splits(spec["data_dir"] / f"{spec['data_name']}.txt")
    attributes, attribute_size = get_item2attribute_json(str(spec["data_dir"] / f"{spec['data_name']}_item2attributes.json"))
    args.max_item = max_item
    args.item_size = max_item + 2
    args.mask_id = max_item + 1
    args.item2attribute = attributes
    args.attribute_size = attribute_size + 1
    args.query_construction = "window"
    model = WindowedMIQS3RecModel(args).to(DEVICE)
    state = torch.load(spec["run"] / "best.pt", map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model, raw_sequences, max_item


def pad_batch(histories: list[list[int]], max_len: int) -> torch.Tensor:
    rows = [([0] * (max_len - len(h)) + h)[-max_len:] for h in histories]
    return torch.tensor(rows, dtype=torch.long, device=DEVICE)


def ranks_from_repr(reprs: torch.Tensor, user_ids: list[int], raw_sequences: list[list[int]], max_item: int, model) -> list[int]:
    weights = candidate_weights(model, max_item)
    scores = reprs @ weights.T
    out = []
    for offset, user_id in enumerate(user_ids):
        target = raw_sequences[user_id][-1]
        row = scores[offset].clone()
        mask_idx = masked_history_indices(raw_sequences[user_id], max_item, target)
        if mask_idx:
            row[torch.tensor(mask_idx, device=DEVICE)] = -torch.inf
        out.append(int((row > row[target - 1]).sum().item()))
    return out


@torch.no_grad()
def score_variant(model, user_ids, raw_sequences, max_item, kind: str, drop_j: int | None = None) -> list[int]:
    max_len = model.args.max_seq_length
    histories = [raw_sequences[uid][:-1] for uid in user_ids]
    loader = DataLoader(
        TestHistoryDataset(histories, max_len, user_ids=user_ids),
        batch_size=BATCH,
        shuffle=False,
    )
    ranks = []
    saved_construction = model.query_construction
    if kind == "repeat_current":
        model.query_construction = "repeat_current"
    for batch_users, input_ids in loader:
        input_ids = input_ids.to(DEVICE)
        if kind == "drop_query":
            query_ids = input_ids.clone()
            if drop_j is None or drop_j < 1:
                raise ValueError("drop_query requires drop_j >= 1")
            query_ids[:, -1 - drop_j] = 0
            encoded = model.finetune_counterfactual(input_ids, query_ids)[:, -1, :]
        else:
            encoded = model.finetune(input_ids)[:, -1, :]
        ranks.extend(ranks_from_repr(encoded, batch_users.tolist(), raw_sequences, max_item, model))
    model.query_construction = saved_construction
    return ranks


@torch.no_grad()
def attention_stats(model, user_ids, raw_sequences) -> dict:
    max_len = model.args.max_seq_length
    n_queries = model.args.num_queries
    captured = []

    original = model.item_encoder.layer[-1].attention.forward

    def hooked(query_states, key_value_states, attention_mask):
        key_layer = original.__self__.transpose_for_scores(original.__self__.key(key_value_states))
        value_layer = original.__self__.transpose_for_scores(original.__self__.value(key_value_states))
        query_contexts = []
        last_attn = []
        attn_mod = original.__self__
        for query_index, query_projection in enumerate(attn_mod.query_list):
            query_layer = attn_mod.transpose_for_scores(query_projection(query_states[:, :, query_index, :]))
            scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / np.sqrt(attn_mod.attention_head_size)
            probabilities = torch.softmax(scores + attention_mask, dim=-1)
            last_attn.append(probabilities[:, :, -1, :].mean(dim=1).cpu())
            context = torch.matmul(probabilities, value_layer)
            context = context.permute(0, 2, 1, 3).contiguous()
            query_contexts.append(context.view(*context.size()[:-2], attn_mod.all_head_size))
        captured.append(torch.stack(last_attn, dim=1))
        contexts = torch.stack(query_contexts, dim=-2)
        return attn_mod.query_level_attention(contexts), contexts

    model.item_encoder.layer[-1].attention.forward = hooked
    loader = DataLoader(
        TestHistoryDataset([raw_sequences[uid][:-1] for uid in user_ids], max_len, user_ids=user_ids),
        batch_size=BATCH,
        shuffle=False,
    )
    query_cos = []
    for batch_users, input_ids in loader:
        input_ids = input_ids.to(DEVICE)
        query_states = model.build_query_states(input_ids)[:, -1, :, :]
        q = torch.nn.functional.normalize(query_states, dim=-1)
        sim = torch.matmul(q, q.transpose(-1, -2))
        query_cos.append(sim.cpu())
        model.finetune(input_ids)
    model.item_encoder.layer[-1].attention.forward = original

    attn = torch.cat(captured, dim=0)
    cos = torch.cat(query_cos, dim=0)
    lengths = np.array([min(len(raw_sequences[uid]) - 1, max_len) for uid in user_ids])
    recent_mass = []
    overlap = []
    entropy = []
    for i, length in enumerate(lengths):
        start = max_len - int(length)
        recent_start = max_len - min(RECENT_W, int(length))
        mass = []
        for j in range(n_queries):
            dist = attn[i, j, start:].numpy()
            dist = dist / (dist.sum() + 1e-8)
            mass.append(float(attn[i, j, recent_start:].sum().item()))
            entropy.append(float(-(dist * np.log(dist + 1e-12)).sum()))
        recent_mass.append(mass)
        pair = []
        for a in range(n_queries):
            for b in range(a + 1, n_queries):
                pair.append(float(torch.minimum(attn[i, a], attn[i, b]).sum().item()))
        overlap.append(float(np.mean(pair)) if pair else float("nan"))
    offdiag = []
    for i in range(cos.size(0)):
        mat = cos[i]
        idx = torch.triu_indices(n_queries, n_queries, offset=1)
        offdiag.append(float(mat[idx[0], idx[1]].mean().item()) if idx.numel() else float("nan"))
    secondary_recent = [float(np.mean(m[1:])) if len(m) > 1 else float("nan") for m in recent_mass]
    return {
        "mean_query_cosine": float(np.nanmean(offdiag)),
        "mean_attention_overlap": float(np.nanmean(overlap)),
        "mean_q0_recent_mass": float(np.mean([m[0] for m in recent_mass])),
        "mean_secondary_recent_mass": float(np.nanmean(secondary_recent)),
        "mean_attention_entropy": float(np.mean(entropy)),
        "n": len(user_ids),
    }


def summarise_rank_shift(base: list[int], variant: list[int], labels: list[str]) -> dict:
    base_a = np.asarray(base)
    var_a = np.asarray(variant)
    delta = var_a - base_a
    out = {
        "n": int(len(base)),
        "mean_delta_rank_variant_minus_full": float(delta.mean()),
        "pct_variant_worse": float(np.mean(delta > 0)),
    }
    for name in ("win", "loss", "unchanged"):
        mask = np.array(labels) == name
        if not mask.any():
            continue
        d = delta[mask]
        out[name] = {
            "n": int(mask.sum()),
            "mean_delta_rank": float(d.mean()),
            "median_delta_rank": float(np.median(d)),
            "pct_rank_improved": float(np.mean(d > 0)),
            "pct_rank_worsened": float(np.mean(d < 0)),
        }
    return out


def probe_spec(spec: dict, rng: np.random.Generator) -> dict:
    print(f"probing {spec['dataset']} on CPU", flush=True)
    model, raw_sequences, max_item = load_model(spec)
    miq_jsonl = spec["run"] / "test_full_sort_per_user.jsonl"
    wins, losses, unchanged = discordant_users(spec["baseline"], miq_jsonl)
    n_unchanged = min(len(unchanged), max(len(wins) + len(losses), 40))
    unchanged_sample = rng.choice(unchanged, size=n_unchanged, replace=False).tolist() if unchanged else []
    user_ids = wins + losses + unchanged_sample
    labels = ["win"] * len(wins) + ["loss"] * len(losses) + ["unchanged"] * len(unchanged_sample)

    full_ranks = score_variant(model, user_ids, raw_sequences, max_item, "full")
    recorded = load_records(miq_jsonl)
    mismatches = sum(int(full_ranks[i] != recorded[uid]["rank"]) for i, uid in enumerate(user_ids))
    repeat_ranks = score_variant(model, user_ids, raw_sequences, max_item, "repeat_current")
    drop_summaries = {}
    for drop_j in range(1, model.args.num_queries):
        dropped = score_variant(model, user_ids, raw_sequences, max_item, "drop_query", drop_j=drop_j)
        drop_summaries[f"drop_q{drop_j}"] = summarise_rank_shift(full_ranks, dropped, labels)

    attn = {}
    for name, subset in (("win", wins), ("loss", losses), ("unchanged", unchanged_sample)):
        if subset:
            attn[name] = attention_stats(model, subset, raw_sequences)

    del model
    return {
        "dataset": spec["dataset"],
        "miq_name": spec["miq_name"],
        "n_win": len(wins),
        "n_loss": len(losses),
        "n_unchanged_sample": len(unchanged_sample),
        "rank_mismatches_vs_jsonl": mismatches,
        "repeat_current": summarise_rank_shift(full_ranks, repeat_ranks, labels),
        "drop_secondary_queries": drop_summaries,
        "attention": attn,
    }


def main() -> None:
    set_seed(42)
    rng = np.random.default_rng(20260822)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": "cpu",
        "note": (
            "Inference-only query interventions on HIT-discordant users plus an unchanged sample. "
            "repeat_current copies the last item into every query slot. "
            "drop_qj zeros the window source j steps before the terminal in query_input_ids only. "
            "delta_rank is variant minus full MIQ (positive = target ranked worse)."
        ),
        "pairs": [probe_spec(spec, rng) for spec in SPECS],
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for row in payload["pairs"]:
        rep = row["repeat_current"]
        print(
            f"{row['dataset']:18s} mismatches={row['rank_mismatches_vs_jsonl']}  "
            f"repeat win Δr={rep.get('win', {}).get('mean_delta_rank', float('nan')):+.2f}  "
            f"loss Δr={rep.get('loss', {}).get('mean_delta_rank', float('nan')):+.2f}"
        )


if __name__ == "__main__":
    main()
