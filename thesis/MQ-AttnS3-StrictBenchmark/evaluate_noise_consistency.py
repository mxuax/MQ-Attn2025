"""Evaluate strict S3Rec checkpoints under deterministic history perturbations.

The test target, full-sort masking history, and sampled candidate manifest are
held fixed.  Only the sequence fed to the encoder is perturbed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LEGACY, WINDOWED = ROOT.parent / "MQ-AttnS3", ROOT.parent / "MQ-AttnS3-WindowedMIQ"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(ROOT)]

from models import S3RecModel
from miq_models import WindowedMIQS3RecModel
from noise_protocol import PERTURBATIONS, aggregate, evaluate_pair, perturb_history
from strict_data import load_strict_splits
from utils import get_item2attribute_json, set_seed


def build_args(parsed, max_item, item2attribute, attribute_size):
    parsed.max_item, parsed.item_size, parsed.mask_id = max_item, max_item + 2, max_item + 1
    parsed.item2attribute, parsed.attribute_size = item2attribute, attribute_size + 1
    parsed.num_queries = 1 if parsed.model == "q1" else (parsed.num_queries or 5)
    if parsed.model == "q1" and parsed.num_queries != 1:
        raise ValueError("q1 requires exactly one query.")
    if parsed.model != "q1" and parsed.num_queries < 2:
        raise ValueError("Windowed MIQ requires at least two queries.")
    parsed.cuda_condition = torch.cuda.is_available() and not parsed.no_cuda
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("q1", "windowed", "windowed_q5"), required=True)
    parser.add_argument("--num_queries", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=LEGACY / "data")
    parser.add_argument("--data_name", default="LastFM")
    parser.add_argument("--candidate_manifest", type=Path, default=None)
    parser.add_argument("--perturbations", nargs="+", choices=PERTURBATIONS, default=PERTURBATIONS)
    parser.add_argument(
        "--candidate_policy",
        choices=("fixed_original_history", "noise_item_excluded"),
        default="fixed_original_history",
        help="Whether to additionally exclude inserted/replacement noise IDs from both rankings.",
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=("full_sort", "sampled_99neg"),
        default=("full_sort", "sampled_99neg"),
        help="LastFM recorded both; thesis claims use full-sort.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--insertion_position", choices=("recent", "random"), default="recent")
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
    parser.add_argument("--skip_per_user", action="store_true", help="Skip writing per-user jsonl files.")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    set_seed(args.seed)
    _, raw_sequences, _, max_item = load_strict_splits(args.data_dir / f"{args.data_name}.txt")
    attributes, attribute_size = get_item2attribute_json(str(args.data_dir / f"{args.data_name}_item2attributes.json"))
    args = build_args(args, max_item, attributes, attribute_size)
    device = torch.device("cuda" if args.cuda_condition else "cpu")
    model = (S3RecModel(args) if args.model == "q1" else WindowedMIQS3RecModel(args)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    if "sampled_99neg" in args.protocols:
        if args.candidate_manifest is None:
            raise ValueError("--candidate_manifest is required for sampled_99neg.")
        candidates = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    else:
        candidates = {"users": []}
    base_histories = [sequence[:-1] for sequence in raw_sequences]
    output = {
        "protocol": "strict_noise_consistency_v1",
        "model": args.model,
        "num_queries": args.num_queries,
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": args.seed,
        "insertion_position": args.insertion_position,
        "protocols": list(args.protocols),
        "candidate_manifest": str(args.candidate_manifest.resolve()) if args.candidate_manifest else None,
        "candidate_policy": args.candidate_policy,
        "results": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for perturbation in args.perturbations:
        perturbed, metadata = zip(*[
            perturb_history(history, raw_sequences[user_id][-1], max_item, perturbation, args.seed, user_id, args.insertion_position)
            for user_id, history in enumerate(base_histories)
        ])
        excluded_noise_items = None
        if args.candidate_policy == "noise_item_excluded":
            if perturbation == "last_item_replacement_random":
                excluded_noise_items = {user_id: info["replacement_item"] for user_id, info in enumerate(metadata)}
            elif perturbation == "random_item_insertion":
                excluded_noise_items = {user_id: info["inserted_item"] for user_id, info in enumerate(metadata)}
            else:
                raise ValueError("noise_item_excluded is defined only for replacement and insertion.")
        output["results"][perturbation] = {}
        for protocol in args.protocols:
            records = evaluate_pair(
                model, base_histories, list(perturbed), raw_sequences, max_item, device, protocol,
                candidates, args.batch_size, excluded_noise_items,
            )
            for record, info in zip(records, metadata):
                record["perturbation"] = perturbation
                record["perturbation_metadata"] = info
            if not args.skip_per_user:
                (args.output_dir / f"{args.candidate_policy}_{perturbation}_{protocol}_per_user.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
                )
            output["results"][perturbation][protocol] = aggregate(records)
    (args.output_dir / f"{args.candidate_policy}_noise_consistency_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
