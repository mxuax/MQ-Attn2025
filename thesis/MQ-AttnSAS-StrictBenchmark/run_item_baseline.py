"""Train and evaluate item-only baselines under strict_matched_v1."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parent
STRICT = ROOT.parent / "MQ-AttnS3-StrictBenchmark"
LEGACY = ROOT.parent / "MQ-AttnS3"
sys.path[:0] = [str(ROOT), str(STRICT), str(LEGACY)]

from convert_s3_to_sas import DATASETS
from models import model_for
from sas_context import architecture_id as context_architecture_id
from strict_data import StrictFinetuneDataset, build_manifest, load_strict_splits, write_manifest
from strict_evaluator import build_candidate_manifest, evaluate, manifest_hash
from utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("sasrec", "sas_miq", "gru4rec", "srgnn"), required=True)
    parser.add_argument("--data_name", default="LastFM")
    parser.add_argument("--data_dir", default=str(ROOT / "data" / "sequences"))
    parser.add_argument("--output_dir", default=str(ROOT / "output"))
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--num_attention_heads", type=int, default=2)
    parser.add_argument("--hidden_act", default="gelu")
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.3)
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5)
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--num_queries", type=int, default=3)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", default="0")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--candidate_manifest")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Load best.pt and re-run full-sort plus sampled-99neg evaluation.",
    )
    return parser.parse_args()


def architecture_id(args):
    return context_architecture_id(
        args.model,
        args.hidden_size,
        args.max_seq_length,
        getattr(args, "num_queries", None),
        args.seed,
    )


def prepare(args):
    set_seed(args.seed)
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    args.device = torch.device("cuda" if args.cuda_condition else "cpu")
    data_file = Path(args.data_dir) / f"{args.data_name}.txt"
    user_ids, raw_sequences, train_sequences, max_item = load_strict_splits(data_file)
    args.max_item = max_item
    args.item_size = max_item + 2
    args.attribute_size = 1
    args.item2attribute = {}
    args.model_name = {"sasrec": "SASRec", "sas_miq": "SASRecWindowedMIQ", "gru4rec": "GRU4Rec", "srgnn": "SRGNN"}[args.model]
    args.architecture_id = architecture_id(args)
    run_dir = Path(args.output_dir) / "strict_matched_v1" / args.data_name / args.architecture_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(data_file, user_ids, raw_sequences, train_sequences, max_item, args.attribute_size)
    write_manifest(manifest, run_dir / "dataset_manifest.json")
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    return raw_sequences, run_dir, manifest


def legacy_aligned_cce_loss(model, output, target_pos, item_size):
    mask = target_pos.gt(0)
    labels = target_pos[mask]
    representations = output[mask]
    logits = representations @ model.item_embeddings.weight[:item_size].T
    return torch.nn.functional.cross_entropy(logits, labels)


def resolve_candidate_path(args, run_dir):
    if args.candidate_manifest:
        return Path(args.candidate_manifest)
    spec = DATASETS.get(args.data_name, {})
    registered = spec.get("candidate") if spec else None
    if registered and Path(registered).exists():
        return Path(registered)
    return run_dir.parent / "sampled_99neg_manifest.json"


def write_results(args, model, raw_sequences, run_dir, manifest, checkpoint_path, elapsed, history=None, best_epoch=None):
    test_loader = DataLoader(
        StrictFinetuneDataset(args, raw_sequences, "test"),
        sampler=SequentialSampler(raw_sequences),
        batch_size=args.batch_size,
    )
    full_metrics, _ = evaluate(
        model,
        test_loader,
        raw_sequences,
        args.max_item,
        args.device,
        "full_sort",
        run_dir / "test_full_sort_per_user.jsonl",
    )
    candidate_path = resolve_candidate_path(args, run_dir)
    if candidate_path.exists():
        candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    else:
        candidates = build_candidate_manifest(raw_sequences, args.max_item, args.seed)
        candidate_path.write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    sampled_metrics, _ = evaluate(
        model,
        test_loader,
        raw_sequences,
        args.max_item,
        args.device,
        "sampled_99neg",
        run_dir / "test_sampled_99neg_per_user.jsonl",
        candidates,
    )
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
    (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    printable = {key: value for key, value in result.items() if key != "history"}
    print(json.dumps(printable, indent=2))
    return result


def train(args, raw_sequences, run_dir, manifest):
    model = model_for(args).to(args.device)
    optimizer = Adam(
        model.parameters(),
        lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.weight_decay,
    )
    train_loader = DataLoader(
        StrictFinetuneDataset(args, raw_sequences, "train"),
        sampler=RandomSampler(raw_sequences),
        batch_size=args.batch_size,
    )
    valid_loader = DataLoader(
        StrictFinetuneDataset(args, raw_sequences, "valid"),
        sampler=SequentialSampler(raw_sequences),
        batch_size=args.batch_size,
    )
    best_path = run_dir / "best.pt"
    best_metrics, best_epoch, stalled, history = None, None, 0, []
    start = time.perf_counter()
    epoch_budget = 1 if args.smoke else args.epochs
    for epoch in range(epoch_budget):
        model.train()
        losses = []
        for batch in train_loader:
            _, input_ids, targets, _, _ = (value.to(args.device) for value in batch)
            loss = legacy_aligned_cce_loss(model, model.finetune(input_ids), targets, args.item_size)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            if args.smoke:
                break
        valid_metrics, _ = evaluate(
            model,
            valid_loader,
            raw_sequences,
            args.max_item,
            args.device,
            "full_sort",
            None,
            observed_tail=2,
        )
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "valid": valid_metrics})
        selection_metrics = [
            valid_metrics["hit@5"],
            valid_metrics["ndcg@5"],
            valid_metrics["hit@10"],
            valid_metrics["ndcg@10"],
            valid_metrics["hit@20"],
            valid_metrics["ndcg@20"],
        ]
        if best_metrics is None or any(
            current > best + 0.001 for current, best in zip(selection_metrics, best_metrics)
        ):
            best_metrics, best_epoch, stalled = selection_metrics, epoch + 1, 0
            torch.save(model.state_dict(), best_path)
        else:
            stalled += 1
            if stalled >= args.patience:
                break
        line = (
            f"epoch {epoch + 1} loss={np.mean(losses):.4f} "
            f"valid HIT@10={valid_metrics['hit@10']:.4f} NDCG@10={valid_metrics['ndcg@10']:.4f}"
        )
        print(line, flush=True)
        with (run_dir / "train.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    torch.save(model.state_dict(), run_dir / "last.pt")
    model.load_state_dict(torch.load(best_path, map_location=args.device))
    return write_results(
        args,
        model,
        raw_sequences,
        run_dir,
        manifest,
        best_path,
        time.perf_counter() - start,
        history,
        best_epoch,
    )


def eval_checkpoint(args, raw_sequences, run_dir, manifest):
    best_path = run_dir / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(best_path)
    model = model_for(args).to(args.device)
    model.load_state_dict(torch.load(best_path, map_location=args.device))
    previous = {}
    results_path = run_dir / "results.json"
    if results_path.exists():
        previous = json.loads(results_path.read_text(encoding="utf-8"))
    return write_results(
        args,
        model,
        raw_sequences,
        run_dir,
        manifest,
        best_path,
        previous.get("training_time_seconds"),
        previous.get("history"),
        previous.get("best_epoch"),
    )


def main():
    args = parse_args()
    raw_sequences, run_dir, manifest = prepare(args)
    if args.eval_only:
        eval_checkpoint(args, raw_sequences, run_dir, manifest)
        return
    train(args, raw_sequences, run_dir, manifest)


if __name__ == "__main__":
    main()
