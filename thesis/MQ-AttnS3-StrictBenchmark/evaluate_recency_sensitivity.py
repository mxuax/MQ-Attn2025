"""PCA@1 against distance-from-terminal deletion and replacement.

Replacement keeps positions and is the cleaner mechanism test. Deletion
left-shifts the prefix. Ineligible users (history shorter than the offset)
are dropped from that cell, not scored as identity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SAS = ROOT.parent / "MQ-AttnSAS-StrictBenchmark"
LEGACY, WINDOWED = ROOT.parent / "MQ-AttnS3", ROOT.parent / "MQ-AttnS3-WindowedMIQ"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(ROOT)]

from noise_protocol import aggregate, evaluate_pair, perturb_offset
from strict_data import load_strict_splits
from utils import get_item2attribute_json, set_seed

OFFSETS = (1, 2, 3, 5, 10)
KINDS = ("replacement", "deletion")


def load_s3(args, max_item, attributes, attribute_size, device):
    from models import S3RecModel
    from miq_models import WindowedMIQS3RecModel

    args.max_item, args.item_size, args.mask_id = max_item, max_item + 2, max_item + 1
    args.item2attribute, args.attribute_size = attributes, attribute_size + 1
    args.num_queries = 1 if args.model == "q1" else args.num_queries
    model = (S3RecModel(args) if args.model == "q1" else WindowedMIQS3RecModel(args)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    return model


def load_sas(args, max_item, device):
    if str(SAS) not in sys.path:
        sys.path.insert(0, str(SAS))
    sys.modules.pop("models", None)
    from models import SASRec, SASRecWindowedMIQ

    args.max_item = max_item
    args.item_size = max_item + 2
    args.mask_id = max_item + 1
    args.attribute_size = 1
    args.item2attribute = {}
    config_path = args.checkpoint.parent / "config.json"
    trained = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if args.model == "sasrec":
        args.num_queries = int(trained.get("num_queries", args.num_queries or 3))
    elif args.num_queries is None:
        args.num_queries = int(trained["num_queries"])
    model = (SASRec(args) if args.model == "sasrec" else SASRecWindowedMIQ(args)).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("s3", "sas"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--num_queries", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--data_name", required=True)
    parser.add_argument("--offsets", default="1,2,3,5,10")
    parser.add_argument("--kinds", default="replacement,deletion")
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
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    set_seed(args.seed)
    _, raw_sequences, _, max_item = load_strict_splits(args.data_dir / f"{args.data_name}.txt")
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    device = torch.device("cuda" if args.cuda_condition else "cpu")
    if args.family == "s3":
        attributes, attribute_size = get_item2attribute_json(str(args.data_dir / f"{args.data_name}_item2attributes.json"))
        model = load_s3(args, max_item, attributes, attribute_size, device)
    else:
        model = load_sas(args, max_item, device)

    base_histories = [sequence[:-1] for sequence in raw_sequences]
    offsets = tuple(int(value) for value in args.offsets.split(",") if value)
    kinds = tuple(kind.strip() for kind in args.kinds.split(",") if kind.strip())
    payload = {
        "protocol": "recency_sensitivity_v1",
        "family": args.family,
        "model": args.model,
        "num_queries": args.num_queries,
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": args.seed,
        "candidate_policy": "fixed_original_history",
        "results": {},
    }
    for kind in kinds:
        payload["results"][kind] = {}
        for offset in offsets:
            eligible_ids, eligible_base, eligible_perturbed = [], [], []
            for user_id, history in enumerate(base_histories):
                perturbed, metadata = perturb_offset(
                    history, raw_sequences[user_id][-1], max_item, kind, offset, args.seed, user_id
                )
                if not metadata["applied"]:
                    continue
                eligible_ids.append(user_id)
                eligible_base.append(history)
                eligible_perturbed.append(perturbed)
            if not eligible_ids:
                payload["results"][kind][str(offset)] = {"num_users": 0}
                continue
            records = evaluate_pair(
                model,
                eligible_base,
                eligible_perturbed,
                raw_sequences,
                max_item,
                device,
                "full_sort",
                {"users": []},
                args.batch_size,
                user_ids=eligible_ids,
            )
            summary = aggregate(records)
            summary["kind"] = kind
            summary["offset"] = offset
            payload["results"][kind][str(offset)] = summary
            print(
                json.dumps(
                    {
                        "kind": kind,
                        "offset": offset,
                        "n": summary["num_users"],
                        "pca@1": summary["consistency"]["pca@1"],
                        "jaccard@10": summary["consistency"]["jaccard@10"],
                    }
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(args.output), "family": args.family, "model": args.model}, indent=2))


if __name__ == "__main__":
    main()
