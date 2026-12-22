"""CPU validation gates for strict data isolation and both model paths."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
LEGACY, WINDOWED = ROOT.parent / "MQ-AttnS3", ROOT.parent / "MQ-AttnS3-WindowedMIQ"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(ROOT)]

from models import S3RecModel
from miq_models import WindowedMIQS3RecModel
from strict_data import StrictFinetuneDataset, StrictPretrainDataset, build_manifest, load_strict_splits
from strict_evaluator import build_candidate_manifest, evaluate


def make_args(max_item, attribute_size, item2attribute, queries):
    return argparse.Namespace(
        max_seq_length=8, max_item=max_item, item_size=max_item + 2, mask_id=max_item + 1,
        attribute_size=attribute_size, item2attribute=item2attribute, mask_p=0.2,
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2, hidden_act="gelu",
        attention_probs_dropout_prob=0.1, hidden_dropout_prob=0.1, initializer_range=0.02,
        num_queries=queries, cuda_condition=False,
    )


def main():
    data_file = LEGACY / "data" / "LastFM.txt"
    user_ids, raw, train, max_item = load_strict_splits(data_file)
    attributes = {str(item): [] for item in range(max_item + 1)}
    for queries, model_type in ((1, S3RecModel), (5, WindowedMIQS3RecModel)):
        args = make_args(max_item, 1, attributes, queries)
        dataset = StrictPretrainDataset(args, train, raw)
        for user_id, partial in dataset.part_sequences:
            assert set(partial).issubset(set(raw[user_id][:-2]))
        assert set(dataset.long_sequence).issubset(set(item for sequence in train for item in sequence))
        sample = dataset[0]
        held_out = set(raw[dataset.part_sequences[0][0]][-2:])
        assert not held_out.intersection(set(sample[3].tolist()) - {0}), "MIP negative exposed held-out item."
        model = model_type(args)
        for sp_mode in ("full", "cheap", "off"):
            args.sp_mode = sp_mode
            args.sp_weight = 0.5
            losses = model.pretrain(*(value.unsqueeze(0) for value in sample))
            assert all(torch.isfinite(loss).item() for loss in losses), (
                f"{model_type.__name__} {sp_mode} pretrain loss is non-finite."
            )
            if sp_mode == "off":
                assert float(losses[3].item()) == 0.0

    eval_args = make_args(max_item, 1, attributes, 1)
    small_raw = raw[:2]
    loader = DataLoader(StrictFinetuneDataset(eval_args, small_raw, "test"), batch_size=2)
    model = S3RecModel(eval_args)
    with tempfile.TemporaryDirectory() as directory:
        candidates = build_candidate_manifest(small_raw, max_item, seed=42)
        metrics, records = evaluate(model, loader, small_raw, max_item, torch.device("cpu"), "full_sort", Path(directory) / "per_user.jsonl")
    assert len(records) == 2 and metrics["num_users"] == 2
    assert all(record["target_item"] not in record["top_items"] or record["rank"] < 20 for record in records)

    from strict_evaluator import masked_history_indices
    # Repeat next-item: target 7 appears in history and must stay unmasked.
    assert masked_history_indices([1, 7, 2, 7], max_item=10, target=7, observed_tail=1) == [0, 1]
    assert 6 not in masked_history_indices([1, 7, 2, 7], max_item=10, target=7, observed_tail=1)
    # Unique Amazon/LastFM sequences: every history ID is masked.
    assert masked_history_indices([1, 2, 3], max_item=10, target=3, observed_tail=1) == [0, 1]
    manifest = build_manifest(data_file, user_ids, raw, train, max_item, 1)
    assert manifest["strict_train_interactions"] == sum(map(len, train))
    print("Strict data/model/evaluator smoke test passed.")


if __name__ == "__main__":
    main()
