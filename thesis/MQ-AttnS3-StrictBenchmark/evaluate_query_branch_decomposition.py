"""Decompose terminal replacement changes into MIQ query/backbone counterfactuals.

For a windowed checkpoint and original/terminal-replaced histories, score:
``A`` original backbone + original MIQ queries, ``B`` perturbed + perturbed,
``C`` original backbone + perturbed MIQ queries, and ``D`` perturbed backbone
+ original MIQ queries.  All variants use the original-history full-sort mask.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
LEGACY, WINDOWED = ROOT.parent / "MQ-AttnS3", ROOT.parent / "MQ-AttnS3-WindowedMIQ"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(ROOT)]

from noise_protocol import TestHistoryDataset, perturb_history, rbo_at_k
from miq_models import WindowedMIQS3RecModel
from strict_data import load_strict_splits
from strict_evaluator import candidate_weights, masked_history_indices
from utils import get_item2attribute_json, set_seed


def rank_topk_margin(scores: torch.Tensor, target_index: int, item_ids: torch.Tensor) -> dict:
    top = torch.topk(scores, k=20)
    rank = int((scores > scores[target_index]).sum().item())
    return {
        "rank": rank,
        "top_items": item_ids[top.indices].tolist(),
        "top1_margin": float(top.values[0] - top.values[1]),
        "target_score": float(scores[target_index]),
    }


def ranking_change(reference: dict, variant: dict) -> dict:
    result = {
        "target_rank_shift": variant["rank"] - reference["rank"],
        "top1_margin_shift": variant["top1_margin"] - reference["top1_margin"],
    }
    for cutoff in (1, 5, 10, 20):
        left, right = reference["top_items"][:cutoff], variant["top_items"][:cutoff]
        intersection = len(set(left).intersection(right))
        result[f"jaccard@{cutoff}"] = intersection / len(set(left).union(right))
        result[f"rbo@{cutoff}"] = rbo_at_k(left, right)
    result["pca@1"] = int(reference["top_items"][0] == variant["top_items"][0])
    return result


def cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(left.flatten(1), right.flatten(1), dim=-1)


@torch.no_grad()
def evaluate(args, model, raw_sequences, max_item, device) -> list[dict]:
    base_histories = [sequence[:-1] for sequence in raw_sequences]
    perturbed, metadata = zip(*[
        perturb_history(
            history,
            raw_sequences[user_id][-1],
            max_item,
            "last_item_replacement_random",
            args.seed,
            user_id,
            "recent",
        )
        for user_id, history in enumerate(base_histories)
    ])
    base_loader = DataLoader(TestHistoryDataset(base_histories, args.max_seq_length), batch_size=args.batch_size)
    perturbed_loader = DataLoader(TestHistoryDataset(perturbed, args.max_seq_length), batch_size=args.batch_size)
    weights, item_ids = candidate_weights(model, max_item), torch.arange(1, max_item + 1, device=device)
    records = []
    model.eval()
    for (user_ids, base), (_, perturbed_ids) in zip(base_loader, perturbed_loader):
        user_ids, base, perturbed_ids = user_ids.to(device), base.to(device), perturbed_ids.to(device)
        variants = {
            "A_original": model.finetune_with_query_contexts(base),
            "B_perturbed": model.finetune_with_query_contexts(perturbed_ids),
            "C_original_backbone_perturbed_query": model.finetune_with_query_contexts(base, perturbed_ids),
            "D_perturbed_backbone_original_query": model.finetune_with_query_contexts(perturbed_ids, base),
        }
        scores_by_variant = {
            name: sequence_output[:, -1, :] @ weights.T for name, (sequence_output, _) in variants.items()
        }
        for offset, user_id in enumerate(user_ids.tolist()):
            observed = masked_history_indices(raw_sequences[user_id], max_item, raw_sequences[user_id][-1], observed_tail=1)
            summaries = {}
            raw_scores = {}
            for name, score_matrix in scores_by_variant.items():
                raw_scores[name] = score_matrix[offset]
                scores = raw_scores[name].clone()
                if observed:
                    scores[torch.tensor(observed, device=device)] = -torch.inf
                summaries[name] = rank_topk_margin(scores, raw_sequences[user_id][-1] - 1, item_ids)
            reference = summaries["A_original"]
            changes = {
                name: ranking_change(reference, summary)
                for name, summary in summaries.items()
                if name != "A_original"
            }
            finite = torch.isfinite(raw_scores["A_original"])
            score_correlations = {
                name: float(
                    torch.corrcoef(torch.stack((raw_scores["A_original"][finite], scores[finite])))[0, 1]
                )
                for name, scores in raw_scores.items()
                if name != "A_original"
            }
            query_a = variants["A_original"][1][offset, -1]
            per_query_l2 = {
                name: (query_a - contexts[offset, -1]).norm(dim=-1).tolist()
                for name, (_, contexts) in variants.items()
                if name != "A_original"
            }
            representations = {
                name: {
                    "sequence_cosine_to_A": float(cosine(variants["A_original"][0][offset, -1:], output[offset, -1:])[0]),
                    "query_context_cosine_to_A": float(
                        cosine(variants["A_original"][1][offset, -1:], contexts[offset, -1:])[0]
                    ),
                    "per_query_l2_to_A": per_query_l2[name],
                }
                for name, (output, contexts) in variants.items()
                if name != "A_original"
            }
            records.append(
                {
                    "user_id": user_id,
                    "target_item": raw_sequences[user_id][-1],
                    "replacement_item": metadata[user_id]["replacement_item"],
                    "variants": summaries,
                    "changes_from_A": changes,
                    "score_correlation_to_A": score_correlations,
                    "representation_cosine_to_A": representations,
                }
            )
    return records


def aggregate(records: list[dict]) -> dict:
    variants = tuple(records[0]["changes_from_A"])
    metrics = ("pca@1", "jaccard@5", "jaccard@10", "jaccard@20", "rbo@10", "target_rank_shift", "top1_margin_shift")
    return {
        "num_users": len(records),
        "variants_vs_A": {
            variant: {
                **{metric: float(np.mean([record["changes_from_A"][variant][metric] for record in records])) for metric in metrics},
                "score_correlation_to_A": float(np.mean([record["score_correlation_to_A"][variant] for record in records])),
                "sequence_cosine_to_A": float(
                    np.mean([record["representation_cosine_to_A"][variant]["sequence_cosine_to_A"] for record in records])
                ),
                "query_context_cosine_to_A": float(
                    np.mean([record["representation_cosine_to_A"][variant]["query_context_cosine_to_A"] for record in records])
                ),
                "per_query_l2_to_A": np.mean(
                    [record["representation_cosine_to_A"][variant]["per_query_l2_to_A"] for record in records],
                    axis=0,
                ).tolist(),
            }
            for variant in variants
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_queries", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=LEGACY / "data")
    parser.add_argument("--data_name", default="LastFM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--gpu_id", default="0")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--num_attention_heads", type=int, default=2)
    parser.add_argument("--hidden_act", default="gelu")
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--skip_per_user", action="store_true")
    args = parser.parse_args()
    if args.num_queries < 2:
        raise ValueError("--num_queries must be at least two.")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    set_seed(args.seed)
    _, raw_sequences, _, max_item = load_strict_splits(args.data_dir / f"{args.data_name}.txt")
    attributes, attribute_size = get_item2attribute_json(str(args.data_dir / f"{args.data_name}_item2attributes.json"))
    args.max_item, args.item_size, args.mask_id = max_item, max_item + 2, max_item + 1
    args.item2attribute, args.attribute_size = attributes, attribute_size + 1
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    device = torch.device("cuda" if args.cuda_condition else "cpu")
    model = WindowedMIQS3RecModel(args).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    records = evaluate(args, model, raw_sequences, max_item, device)
    result = {
        "protocol": "terminal_replacement_query_branch_decomposition_v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "num_queries": args.num_queries,
        "candidate_policy": "fixed_original_history",
        "semantics": {
            "A_original": "original backbone + original MIQ query",
            "B_perturbed": "perturbed backbone + perturbed MIQ query",
            "C_original_backbone_perturbed_query": "original backbone + perturbed MIQ query",
            "D_perturbed_backbone_original_query": "perturbed backbone + original MIQ query",
        },
        "aggregate": aggregate(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not args.skip_per_user:
        args.output.with_suffix(".per_user.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
