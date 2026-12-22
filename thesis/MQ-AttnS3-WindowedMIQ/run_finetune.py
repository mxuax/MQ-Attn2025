"""Finetune paper-aligned Windowed MIQ-S3Rec without touching legacy code."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

PROJECT_ROOT = Path(__file__).resolve().parent
LEGACY_ROOT = PROJECT_ROOT.parent / "MQ-AttnS3"
sys.path.insert(0, str(LEGACY_ROOT))

from datasets import SASRecDataset
from utils import EarlyStopping, check_path, get_item2attribute_json, get_user_seqs, set_seed
from miq_models import WindowedMIQS3RecModel
from miq_trainer import WindowedMIQFinetuneTrainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=str(LEGACY_ROOT / "data"), type=str)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "output"), type=str)
    parser.add_argument("--data_name", default="LastFM", type=str)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--num_attention_heads", type=int, default=2)
    parser.add_argument("--hidden_act", default="gelu", choices=["gelu", "relu", "swish"])
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.3)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--num_queries", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", default="0", type=str)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--legacy_checkpoint", default=None, type=str)
    parser.add_argument("--windowed_pretrained_path", default=None, type=str)
    parser.add_argument("--do_eval", action="store_true")
    return parser.parse_args()


def export_config(args):
    """Return JSON-safe experiment metadata without datasets or sparse matrices."""

    excluded = {"item2attribute", "train_matrix", "writer"}
    return {key: value for key, value in vars(args).items() if key not in excluded}


def main():
    args = parse_args()
    if args.num_queries < 2:
        raise ValueError("Use the legacy S3Rec implementation for num_queries=1.")
    if args.legacy_checkpoint and args.windowed_pretrained_path:
        raise ValueError("Specify only one warm-start checkpoint option.")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    set_seed(args.seed)

    args.data_file = str(Path(args.data_dir) / f"{args.data_name}.txt")
    attribute_file = Path(args.data_dir) / f"{args.data_name}_item2attributes.json"
    user_seq, max_item, valid_rating_matrix, test_rating_matrix = get_user_seqs(args.data_file)
    args.item_size = max_item + 2
    args.mask_id = max_item + 1
    args.item2attribute, attribute_size = get_item2attribute_json(str(attribute_file))
    args.attribute_size = attribute_size + 1
    args.train_matrix = valid_rating_matrix
    args.loss_type = "CCE"
    args.sample_num = 0
    args.writer = None

    run_name = f"WindowedMIQS3Rec-{args.data_name}-q{args.num_queries}-h{args.hidden_size}-seed{args.seed}"
    run_dir = Path(args.output_dir) / args.data_name / run_name
    check_path(str(run_dir))
    args.log_file = str(run_dir / "train.log")
    args.checkpoint_path = str(run_dir / "best.pt")
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(export_config(args), handle, indent=2, default=str)

    train_dataset = SASRecDataset(args, user_seq, data_type="train")
    valid_dataset = SASRecDataset(args, user_seq, data_type="valid")
    test_dataset = SASRecDataset(args, user_seq, data_type="test")
    train_loader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=args.batch_size)
    valid_loader = DataLoader(valid_dataset, sampler=SequentialSampler(valid_dataset), batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, sampler=SequentialSampler(test_dataset), batch_size=args.batch_size)

    model = WindowedMIQS3RecModel(args)
    trainer = WindowedMIQFinetuneTrainer(model, train_loader, valid_loader, test_loader, args)
    if args.legacy_checkpoint:
        print(model.load_legacy_backbone(args.legacy_checkpoint))
    elif args.windowed_pretrained_path:
        trainer.load(args.windowed_pretrained_path)

    started_at = time.perf_counter()
    if args.do_eval:
        trainer.load(args.checkpoint_path)
    else:
        early_stopping = EarlyStopping(args.checkpoint_path, patience=args.patience, verbose=True)
        for epoch in range(args.epochs):
            train_info, _ = trainer.train(epoch)
            scores, valid_info = trainer.valid(epoch, full_sort=True, verbose=True)
            early_stopping(np.array(scores), trainer.model)
            print(train_info)
            if early_stopping.early_stop:
                break
        trainer.model.load_state_dict(torch.load(args.checkpoint_path, map_location=trainer.device))

    trainer.args.train_matrix = test_rating_matrix
    scores, test_info = trainer.test(0, full_sort=True, verbose=True)
    elapsed_seconds = time.perf_counter() - started_at
    result = {
        "model": "WindowedMIQS3Rec",
        "mechanism": "windowed_dummy_item_query",
        "dataset": args.data_name,
        "seed": args.seed,
        "metrics": test_info,
        "scores": scores,
        "checkpoint_path": args.checkpoint_path,
        "training_time_seconds": elapsed_seconds,
        "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated() if args.cuda_condition else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": export_config(args),
    }
    with open(run_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
