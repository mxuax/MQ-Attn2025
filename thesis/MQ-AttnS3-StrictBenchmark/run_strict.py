"""Matched strict S3Rec q1 / Windowed MIQ q5 pretraining and finetuning runner."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "MQ-AttnS3"
WINDOWED = ROOT.parent / "MQ-AttnS3-WindowedMIQ"
TPGCR = ROOT.parent / "MQ-AttnS3-TPGCR"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(TPGCR), str(ROOT)]

from models import S3RecModel
from miq_models import WindowedMIQS3RecModel
from tpgcr_models import TPGCRS3RecModel
from trainers import PretrainTrainer
from utils import get_item2attribute_json, set_seed
from strict_data import StrictFinetuneDataset, StrictPretrainDataset, build_manifest, load_strict_splits, write_manifest
from strict_evaluator import build_candidate_manifest, evaluate, manifest_hash


PRETRAIN_RESUME_FORMAT = "strict_pretrain_resume_v1"


def capture_rng_state() -> dict:
    """Capture all RNGs needed to continue the next pretraining epoch exactly."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _rng_byte_tensor(value) -> torch.Tensor:
    """CPU uint8 tensor. torch.load(map_location=cuda) would otherwise move RNG state to GPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", dtype=torch.uint8).contiguous()
    return torch.tensor(value, dtype=torch.uint8, device="cpu")


def restore_rng_state(state: dict) -> None:
    """Restore the RNG state saved after a completed pretraining epoch."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(_rng_byte_tensor(state["torch_cpu"]))
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all([_rng_byte_tensor(item) for item in state["torch_cuda"]])


def save_pretrain_resume_checkpoint(trainer, path: Path, next_epoch: int) -> None:
    """Save model, Adam, epoch and RNG state for exact pretraining continuation."""
    torch.save(
        {
            "format": PRETRAIN_RESUME_FORMAT,
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optim.state_dict(),
            "next_epoch": next_epoch,
            "rng_state": capture_rng_state(),
        },
        path,
    )


def load_pretrain_resume_checkpoint(trainer, path: Path, device: torch.device) -> int:
    """Restore a complete pretraining state and return its next epoch index."""
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("format") != PRETRAIN_RESUME_FORMAT:
        raise ValueError(f"{path} is not a {PRETRAIN_RESUME_FORMAT} checkpoint.")
    next_epoch = checkpoint.get("next_epoch")
    if not isinstance(next_epoch, int) or next_epoch < 0:
        raise ValueError(f"{path} has no valid next_epoch.")
    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.optim.load_state_dict(checkpoint["optimizer_state_dict"])
    restore_rng_state(checkpoint["rng_state"])
    return next_epoch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pretrain", "finetune", "evaluate"))
    parser.add_argument("--model", choices=("q1", "windowed", "windowed_q5", "tpgcr", "last_fm"), required=True)
    parser.add_argument("--data_dir", default=str(LEGACY / "data"))
    parser.add_argument("--output_dir", default=str(ROOT / "output"))
    parser.add_argument("--data_name", default="LastFM")
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--num_attention_heads", type=int, default=2)
    parser.add_argument("--hidden_act", default="gelu")
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--num_queries", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--pre_epochs", type=int, default=700)
    parser.add_argument("--pre_batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--mask_p", type=float, default=0.2)
    parser.add_argument("--aap_weight", type=float, default=0.2)
    parser.add_argument("--mip_weight", type=float, default=1.0)
    parser.add_argument("--map_weight", type=float, default=1.0)
    parser.add_argument("--sp_weight", type=float, default=0.5)
    parser.add_argument(
        "--sp_mode",
        choices=("full", "cheap", "off"),
        default="full",
        help="full: official three extra encodes; cheap: encode SP context once, "
        "mean-pool pos/neg span embeddings; off: skip SP encodes and loss.",
    )
    parser.add_argument(
        "--run_id_suffix",
        default="",
        help="Appended to the run directory name. Use this to isolate ablations "
        "from registered strict_matched_v1 checkpoints.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", default="0")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--checkpoint_selection",
        default="legacy_six_metric_or_delta_0.001",
        choices=("legacy_six_metric_or_delta_0.001", "valid_hit10"),
        help="Finetune checkpoint rule. valid_hit10 ignores the six-metric OR early-stop drift.",
    )
    parser.add_argument("--pretrained_path")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--candidate_manifest")
    parser.add_argument(
        "--resume_pretrain_path",
        help="Warm-resume pretraining from model weights only; optimizer state is not available in legacy checkpoints.",
    )
    parser.add_argument(
        "--pretrain_start_epoch",
        type=int,
        default=0,
        help="First zero-based epoch index for a warm-resumed pretraining schedule.",
    )
    parser.add_argument(
        "--resume_pretrain_state_path",
        help="Exact pretraining resume checkpoint with model, Adam, epoch and RNG state.",
    )
    parser.add_argument("--use_gated_context_residual", action="store_true")
    parser.add_argument("--context_window_size", type=int, default=3)
    parser.add_argument("--context_aggregator", choices=("attention", "mean"), default="attention")
    parser.add_argument("--disable_context_gate", action="store_true")
    parser.add_argument("--context_gate_hidden_size", type=int, default=None)
    parser.add_argument("--context_gate_dropout", type=float, default=0.0)
    parser.add_argument("--context_residual_alpha_init", type=float, default=1e-4)
    parser.add_argument("--context_residual_fixed_alpha", action="store_true")
    parser.add_argument("--context_residual_use_layernorm", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def prepare(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    args.device = torch.device("cuda" if args.cuda_condition else "cpu")
    set_seed(args.seed)
    args.num_queries = args.num_queries or (1 if args.model in {"q1", "tpgcr"} else 5)
    if args.model in {"q1", "tpgcr"} and args.num_queries != 1:
        raise ValueError("q1 and tpgcr require exactly one S3Rec query.")
    if args.model in {"windowed", "windowed_q5", "last_fm"} and args.num_queries < 2:
        raise ValueError(f"{args.model} requires at least two queries.")
    args.data_file = str(Path(args.data_dir) / f"{args.data_name}.txt")
    args.item2attribute, attribute_size = get_item2attribute_json(str(Path(args.data_dir) / f"{args.data_name}_item2attributes.json"))
    user_ids, raw_sequences, train_sequences, max_item = load_strict_splits(args.data_file)
    args.max_item = max_item
    args.item_size, args.mask_id, args.attribute_size = max_item + 2, max_item + 1, attribute_size + 1
    if args.model == "q1":
        args.architecture_id, args.model_name = "q1", "OriginalS3Rec"
    elif args.model == "tpgcr":
        suffix = "_ungated" if args.disable_context_gate else ""
        args.architecture_id, args.model_name = f"tpgcr_q{args.context_window_size}{suffix}", "TPGCRS3Rec"
    elif args.model == "last_fm":
        args.architecture_id, args.model_name = f"last_fm_q{args.num_queries}", "LastItemMultiProjectionS3Rec"
    else:
        args.architecture_id, args.model_name = f"windowed_q{args.num_queries}", "WindowedMIQS3Rec"
    run_id = f"{args.architecture_id}-h{args.hidden_size}-seed{args.seed}"
    if args.run_id_suffix:
        run_id += f"-{args.run_id_suffix}"
    elif args.sp_mode != "full":
        run_id += f"-sp{args.sp_mode}"
    run_dir = Path(args.output_dir) / "strict_matched_v1" / args.data_name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.data_file, user_ids, raw_sequences, train_sequences, max_item, args.attribute_size)
    write_manifest(manifest, run_dir / "dataset_manifest.json")
    return raw_sequences, train_sequences, run_dir, manifest


def model_for(args):
    if args.model in {"q1", "last_fm"}:
        return S3RecModel(args)
    if args.model == "tpgcr":
        return TPGCRS3RecModel(args)
    return WindowedMIQS3RecModel(args)


def save_config(args, run_dir, manifest):
    values = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key not in {"item2attribute", "device"}}
    values["dataset_manifest_sha256"] = manifest_hash(manifest)
    values["loss_candidate_space"] = "legacy_rows_0_to_mask_id"
    values["checkpoint_selection"] = args.checkpoint_selection
    values["full_sort_candidate_space"] = "real_items_1_to_max_item"
    values["full_sort_history_mask"] = "negative_infinity_except_held_out_target"
    (run_dir / "config.json").write_text(json.dumps(values, indent=2, sort_keys=True), encoding="utf-8")


def legacy_aligned_cce_loss(model, output, target_pos, item_size):
    """Match legacy CCE training while keeping strict pretraining/evaluation."""

    mask = target_pos.gt(0)
    labels = target_pos[mask]
    representations = output[mask]
    # Rows [0, item_size) match legacy S3Rec / WindowedMIQ CCE exactly:
    # padding and mask rows remain in the softmax denominator; q5 dummy rows do not.
    logits = representations @ model.item_embeddings.weight[:item_size].T
    return torch.nn.functional.cross_entropy(logits, labels)


def finetune(args, raw_sequences, run_dir, manifest):
    if not args.pretrained_path:
        raise ValueError("--pretrained_path is required for strict finetuning.")
    model = model_for(args).to(args.device)
    if args.model == "tpgcr":
        args.init_transfer_report = model.load_q1_checkpoint(args.pretrained_path, map_location=args.device)
    else:
        model.load_state_dict(torch.load(args.pretrained_path, map_location=args.device))
    optimizer = Adam(model.parameters(), lr=args.lr, betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.weight_decay)
    train_loader = DataLoader(StrictFinetuneDataset(args, raw_sequences, "train"), sampler=RandomSampler(raw_sequences), batch_size=args.batch_size)
    valid_loader = DataLoader(StrictFinetuneDataset(args, raw_sequences, "valid"), sampler=SequentialSampler(raw_sequences), batch_size=args.batch_size)
    # Keep stable, human-readable checkpoints for later evaluation.  ``best.pt``
    # remains the backward-compatible canonical path; the epoch-stamped copy
    # prevents a later improvement from erasing the previously selected state.
    best_path, last_path, best_metrics, best_epoch, stalled = (
        run_dir / "best.pt",
        run_dir / "last.pt",
        None,
        None,
        0,
    )
    history, start = [], time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        if args.model == "tpgcr":
            model.reset_gcr_diagnostics()
        losses = []
        for batch in train_loader:
            _, input_ids, targets, _, _ = (value.to(args.device) for value in batch)
            loss = legacy_aligned_cce_loss(model, model.finetune(input_ids), targets, args.item_size)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        train_gcr = model.gcr_diagnostics(reset=True) if args.model == "tpgcr" else None
        if args.model == "tpgcr":
            model.reset_gcr_diagnostics()
        valid_metrics, _ = evaluate(
            model,
            valid_loader,
            raw_sequences,
            args.max_item,
            args.device,
            "full_sort",
            run_dir / "validation_per_user.jsonl",
            observed_tail=2,
        )
        valid_gcr = model.gcr_diagnostics(reset=True) if args.model == "tpgcr" else None
        history.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "valid": valid_metrics,
             **({"gcr_train": train_gcr, "gcr_valid": valid_gcr} if args.model == "tpgcr" else {})}
        )
        selection_metrics = [
            valid_metrics["hit@5"],
            valid_metrics["ndcg@5"],
            valid_metrics["hit@10"],
            valid_metrics["ndcg@10"],
            valid_metrics["hit@20"],
            valid_metrics["ndcg@20"],
        ]
        if args.checkpoint_selection == "valid_hit10":
            improved = best_metrics is None or valid_metrics["hit@10"] > best_metrics[2] + 1e-12
        else:
            improved = best_metrics is None or any(
                current > best + 0.001 for current, best in zip(selection_metrics, best_metrics)
            )
        if improved:
            best_metrics, best_epoch, stalled = selection_metrics, epoch + 1, 0
            torch.save(model.state_dict(), best_path)
            torch.save(model.state_dict(), run_dir / f"best_epoch-{best_epoch}.pt")
        else:
            stalled += 1
            if stalled >= args.patience:
                break
    torch.save(model.state_dict(), last_path)
    model.load_state_dict(torch.load(best_path, map_location=args.device))
    write_results(args, model, raw_sequences, run_dir, manifest, best_path, time.perf_counter() - start, history, best_epoch)


def write_results(args, model, raw_sequences, run_dir, manifest, checkpoint_path, elapsed, history=None, best_epoch=None):
    test_loader = DataLoader(StrictFinetuneDataset(args, raw_sequences, "test"), sampler=SequentialSampler(raw_sequences), batch_size=args.batch_size)
    if args.model == "tpgcr":
        model.reset_gcr_diagnostics()
    full_metrics, _ = evaluate(model, test_loader, raw_sequences, args.max_item, args.device, "full_sort", run_dir / "test_full_sort_per_user.jsonl")
    candidate_path = Path(args.candidate_manifest) if args.candidate_manifest else run_dir.parent / "sampled_99neg_manifest.json"
    if candidate_path.exists():
        candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    else:
        candidates = build_candidate_manifest(raw_sequences, args.max_item, args.seed)
        candidate_path.write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    sampled_metrics, _ = evaluate(model, test_loader, raw_sequences, args.max_item, args.device, "sampled_99neg", run_dir / "test_sampled_99neg_per_user.jsonl", candidates)
    result = {
        "protocol": "strict_matched_v1",
        "model": args.model_name,
        "architecture_id": args.architecture_id,
        "dataset_manifest_sha256": manifest_hash(manifest),
        "candidate_manifest_path": str(candidate_path.resolve()),
        "candidate_manifest_sha256": manifest_hash(candidates),
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "full_sort": full_metrics,
        "sampled_99neg": sampled_metrics,
        "training_time_seconds": elapsed,
        "best_epoch": best_epoch,
        "history": history,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if args.model == "tpgcr":
        result["gcr_diagnostics"] = model.gcr_diagnostics(reset=True)
        result["init_transfer_report"] = getattr(args, "init_transfer_report", None)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    args = parse_args()
    raw_sequences, train_sequences, run_dir, manifest = prepare(args)
    save_config(args, run_dir, manifest)
    if args.stage == "pretrain":
        args.log_file = str(run_dir / "pretrain.log")
        model = model_for(args)
        if args.resume_pretrain_path and args.resume_pretrain_state_path:
            raise ValueError("Choose either --resume_pretrain_path or --resume_pretrain_state_path.")
        trainer = PretrainTrainer(model, None, None, None, args)
        start_epoch = args.pretrain_start_epoch
        if args.resume_pretrain_path:
            trainer.model.load_state_dict(torch.load(args.resume_pretrain_path, map_location=args.device))
            print(
                "Warm-resuming pretraining from model weights only; "
                "Adam optimizer moments are intentionally reinitialized."
            )
        if args.resume_pretrain_state_path:
            start_epoch = load_pretrain_resume_checkpoint(
                trainer, Path(args.resume_pretrain_state_path), args.device
            )
            print(f"Exactly resuming pretraining from epoch {start_epoch}.")
        if start_epoch < 0:
            raise ValueError("The pretraining start epoch must be non-negative.")
        if start_epoch >= args.pre_epochs:
            print(f"Pretraining already complete at epoch {start_epoch}.")
            return
        last_epoch_index = args.pre_epochs - 1
        for epoch in range(start_epoch, args.pre_epochs):
            dataset = StrictPretrainDataset(args, train_sequences, raw_sequences)
            loader = DataLoader(dataset, sampler=RandomSampler(dataset), batch_size=args.pre_batch_size)
            trainer.pretrain(epoch, loader)
            save_pretrain_resume_checkpoint(
                trainer, run_dir / "pretrain_resume_last.pt", epoch + 1
            )
            is_last = epoch == last_epoch_index
            if (epoch + 1) % args.save_every == 0 or is_last:
                trainer.save(str(run_dir / f"pretrain_epoch-{epoch + 1}.pt"))
            if is_last:
                save_pretrain_resume_checkpoint(
                    trainer,
                    run_dir / f"pretrain_epoch-{epoch + 1}_resume.pt",
                    epoch + 1,
                )
    else:
        if args.stage == "evaluate":
            if not args.checkpoint_path:
                raise ValueError("--checkpoint_path is required for evaluation.")
            model = model_for(args).to(args.device)
            model.load_state_dict(torch.load(args.checkpoint_path, map_location=args.device))
            write_results(args, model, raw_sequences, run_dir, manifest, args.checkpoint_path, 0.0)
        else:
            finetune(args, raw_sequences, run_dir, manifest)


if __name__ == "__main__":
    main()
