"""Evaluate a Windowed MIQ-S3Rec checkpoint with S3-Rec's sampled protocol.

For each user, this script ranks the held-out final item against 99 uniformly
sampled items that do not occur anywhere in that user's interaction history.
The candidate order is ``[positive, 99 negatives]``, matching the expectation
of the legacy sampled-ranking metric implementation.
"""

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, SequentialSampler


PROJECT_ROOT = Path(__file__).resolve().parent
LEGACY_ROOT = PROJECT_ROOT.parent / "MQ-AttnS3"
sys.path.insert(0, str(LEGACY_ROOT))

from datasets import SASRecDataset
from miq_models import WindowedMIQS3RecModel
from miq_trainer import WindowedMIQFinetuneTrainer
from utils import check_path, get_item2attribute_json, get_user_seqs, set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data_dir", default=str(LEGACY_ROOT / "data"), type=Path)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "output" / "paper_protocol"), type=Path)
    parser.add_argument("--data_name", default="LastFM", type=str)
    parser.add_argument("--hidden_size", default=128, type=int)
    parser.add_argument("--num_hidden_layers", default=2, type=int)
    parser.add_argument("--num_attention_heads", default=2, type=int)
    parser.add_argument("--hidden_act", default="gelu", choices=["gelu", "relu", "swish"])
    parser.add_argument("--attention_probs_dropout_prob", default=0.3, type=float)
    parser.add_argument("--hidden_dropout_prob", default=0.5, type=float)
    parser.add_argument("--initializer_range", default=0.02, type=float)
    parser.add_argument("--max_seq_length", default=50, type=int)
    parser.add_argument("--num_queries", default=5, type=int)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--lr", default=5e-4, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--adam_beta1", default=0.9, type=float)
    parser.add_argument("--adam_beta2", default=0.999, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--gpu_id", default="0", type=str)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--num_negatives", default=99, type=int)
    return parser.parse_args()


def build_negative_samples(user_sequences, max_item, num_negatives, seed):
    """Return deterministic 99-negative lists, excluding all user interactions."""

    all_items = set(range(1, max_item + 1))
    rng = random.Random(seed)
    negative_samples = []

    for user_id, sequence in enumerate(user_sequences):
        available = sorted(all_items.difference(sequence))
        if len(available) < num_negatives:
            raise ValueError(
                f"User {user_id} has only {len(available)} available negatives; "
                f"cannot sample {num_negatives} without replacement."
            )
        negative_samples.append(rng.sample(available, num_negatives))

    return negative_samples


def main():
    args = parse_args()
    if args.num_negatives != 99:
        raise ValueError("Paper-protocol evaluation requires exactly 99 negative items per user.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    args.output_dir = args.output_dir / args.data_name / (
        f"WindowedMIQS3Rec-q{args.num_queries}-h{args.hidden_size}-seed{args.seed}"
    )
    check_path(str(args.output_dir))
    args.log_file = str(args.output_dir / "evaluation.log")
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    set_seed(args.seed)

    args.data_file = str(args.data_dir / f"{args.data_name}.txt")
    user_sequences, max_item, _, _ = get_user_seqs(args.data_file)
    args.item_size = max_item + 2
    args.mask_id = max_item + 1
    args.item2attribute, attribute_size = get_item2attribute_json(
        str(args.data_dir / f"{args.data_name}_item2attributes.json")
    )
    args.attribute_size = attribute_size + 1
    args.loss_type = "CCE"
    args.sample_num = 0
    args.writer = None

    negatives = build_negative_samples(user_sequences, max_item, args.num_negatives, args.seed)
    candidate_manifest = [
        {"user_id": user_id, "target": sequence[-1], "negatives": negatives[user_id]}
        for user_id, sequence in enumerate(user_sequences)
    ]
    manifest_bytes = json.dumps(candidate_manifest, separators=(",", ":")).encode("utf-8")
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_path = args.output_dir / "candidates.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(candidate_manifest, handle)

    test_dataset = SASRecDataset(args, user_sequences, test_neg_items=negatives, data_type="test")
    test_loader = DataLoader(
        test_dataset, sampler=SequentialSampler(test_dataset), batch_size=args.batch_size
    )
    model = WindowedMIQS3RecModel(args)
    trainer = WindowedMIQFinetuneTrainer(model, None, None, test_loader, args)
    trainer.load(str(args.checkpoint))
    scores, metrics = trainer.test(epoch=0, full_sort=False, verbose=True)

    result = {
        "model": "WindowedMIQS3Rec",
        "dataset": args.data_name,
        "protocol": "leave-one-out, positive plus 99 uniform unseen negatives",
        "candidate_count": 100,
        "num_users": len(user_sequences),
        "candidate_seed": args.seed,
        "candidate_manifest": str(manifest_path),
        "candidate_manifest_sha256": manifest_hash,
        "checkpoint": str(args.checkpoint),
        "metrics": metrics,
        "scores": scores,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(args.output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
