"""Pretrain the independent paper-aligned Windowed MIQ-S3Rec model."""

import argparse
import json
import os
from pathlib import Path
import sys

from torch.utils.data import DataLoader, RandomSampler
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
LEGACY_ROOT = PROJECT_ROOT.parent / "MQ-AttnS3"
sys.path.insert(0, str(LEGACY_ROOT))

from datasets import PretrainDataset
from trainers import PretrainTrainer
from utils import check_path, get_item2attribute_json, get_user_seqs_long, set_seed
from miq_models import WindowedMIQS3RecModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=str(LEGACY_ROOT / "data"), type=str)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "output" / "pretrain"), type=str)
    parser.add_argument("--data_name", default="LastFM", type=str)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--num_attention_heads", type=int, default=2)
    parser.add_argument("--hidden_act", default="gelu", choices=["gelu", "relu", "swish"])
    # Match the historical LastFM pretraining configuration for a controlled
    # comparison against MQ-AttnS3/our_model/Pretrain-LastFM-5-128.txt.
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--num_queries", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--pre_epochs", type=int, default=700)
    parser.add_argument("--pre_batch_size", type=int, default=256)
    parser.add_argument("--mask_p", type=float, default=0.2)
    parser.add_argument("--aap_weight", type=float, default=0.2)
    parser.add_argument("--mip_weight", type=float, default=1.0)
    parser.add_argument("--map_weight", type=float, default=1.0)
    parser.add_argument("--sp_weight", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", default="0", type=str)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--legacy_checkpoint", default=None, type=str)
    parser.add_argument("--resume_checkpoint", default=None, type=str)
    return parser.parse_args()


def export_config(args):
    return {key: value for key, value in vars(args).items() if key != "item2attribute"}


def main():
    args = parse_args()
    if args.num_queries < 2:
        raise ValueError("Windowed MIQ pretraining requires num_queries >= 2.")
    if args.legacy_checkpoint and args.resume_checkpoint:
        raise ValueError("Specify either --legacy_checkpoint or --resume_checkpoint, not both.")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    args.data_file = str(data_dir / f"{args.data_name}.txt")
    user_seq, max_item, long_sequence = get_user_seqs_long(args.data_file)
    args.item2attribute, attribute_size = get_item2attribute_json(
        str(data_dir / f"{args.data_name}_item2attributes.json")
    )
    args.item_size = max_item + 2
    args.mask_id = max_item + 1
    args.attribute_size = attribute_size + 1
    args.model_name = "WindowedMIQS3Rec"

    run_name = f"WindowedMIQS3Rec-{args.data_name}-q{args.num_queries}-h{args.hidden_size}-seed{args.seed}"
    run_dir = Path(args.output_dir) / args.data_name / run_name
    check_path(str(run_dir))
    args.log_file = str(run_dir / "pretrain.log")
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(export_config(args), handle, indent=2, default=str)

    model = WindowedMIQS3RecModel(args)
    trainer = PretrainTrainer(model, None, None, None, args)
    if args.legacy_checkpoint:
        print(model.load_legacy_backbone(args.legacy_checkpoint))
    elif args.resume_checkpoint:
        trainer.load(args.resume_checkpoint)

    for epoch in range(args.pre_epochs):
        dataset = PretrainDataset(args, user_seq, long_sequence)
        dataloader = DataLoader(dataset, sampler=RandomSampler(dataset), batch_size=args.pre_batch_size)
        trainer.pretrain(epoch, dataloader)
        if (epoch + 1) % args.save_every == 0:
            trainer.save(str(run_dir / f"epoch-{epoch + 1}.pt"))


if __name__ == "__main__":
    main()
