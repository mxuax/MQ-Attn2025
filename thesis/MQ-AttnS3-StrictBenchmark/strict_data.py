"""Strict, auditable LastFM data utilities.

All pretraining material is derived exclusively from ``items[:-2]``.  The
validation and test interactions are retained only for finetuning evaluation.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import Dataset


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def load_strict_splits(data_file: str | Path):
    """Return raw sequences and strict train-only sequences for leave-one-out."""
    data_file = Path(data_file)
    raw_sequences, user_ids = [], []
    for line in data_file.read_text(encoding="utf-8").splitlines():
        user, items = line.strip().split(" ", 1)
        sequence = [int(item) for item in items.split()]
        if len(sequence) < 3:
            raise ValueError(f"User {user} has fewer than three interactions.")
        user_ids.append(user)
        raw_sequences.append(sequence)
    max_item = max(max(sequence) for sequence in raw_sequences)
    train_sequences = [sequence[:-2] for sequence in raw_sequences]
    return user_ids, raw_sequences, train_sequences, max_item


def build_manifest(data_file, user_ids, raw_sequences, train_sequences, max_item, attribute_size):
    """Create a content-addressed record of strict data boundaries."""
    data_bytes = Path(data_file).read_bytes()
    split_targets = [
        {"user_id": user, "valid_target": seq[-2], "test_target": seq[-1]}
        for user, seq in zip(user_ids, raw_sequences)
    ]
    return {
        "protocol": "strict_matched_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_file": str(Path(data_file).resolve()),
        "raw_data_sha256": sha256_bytes(data_bytes),
        "num_users": len(raw_sequences),
        "max_real_item_id": max_item,
        "attribute_size_including_padding": attribute_size,
        "split_rule": {"pretrain_and_finetune_train": "items[:-2]", "valid_target": "items[-2]", "test_target": "items[-1]"},
        "split_targets_sha256": sha256_json(split_targets),
        "strict_train_pool_sha256": sha256_json(train_sequences),
        "strict_train_interactions": sum(map(len, train_sequences)),
    }


def write_manifest(manifest, output_path):
    Path(output_path).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def random_unseen(rng, excluded, max_item):
    candidates = max_item - len(set(item for item in excluded if 1 <= item <= max_item))
    if candidates <= 0:
        raise ValueError("No unseen real item is available for negative sampling.")
    while True:
        value = rng.randint(1, max_item)
        if value not in excluded:
            return value


class StrictPretrainDataset(Dataset):
    """S3Rec pretraining samples whose sequences and SP pool are train-only."""

    def __init__(self, args, train_sequences, raw_sequences=None):
        self.args = args
        self.train_sequences = train_sequences
        self.raw_sequences = raw_sequences
        self.long_sequence = [item for sequence in train_sequences for item in sequence]
        if not self.long_sequence:
            raise ValueError("Strict SP pool is empty.")
        self.part_sequences = []
        for user_id, sequence in enumerate(train_sequences):
            context = sequence[-args.max_seq_length :]
            self.part_sequences.extend((user_id, context[:index + 1]) for index in range(len(context)))

    def __len__(self):
        return len(self.part_sequences)

    def __getitem__(self, index):
        user_id, sequence = self.part_sequences[index]
        item_set = set(sequence)
        # Held-out interactions never act as a current user's MIP negatives.
        if self.raw_sequences is not None:
            item_set.update(self.raw_sequences[user_id][-2:])
        masked_items, negatives = [], []
        for item in sequence[:-1]:
            if random.random() < self.args.mask_p:
                masked_items.append(self.args.mask_id)
                negatives.append(random_unseen(random, item_set, self.args.max_item))
            else:
                masked_items.append(item)
                negatives.append(item)
        masked_items.append(self.args.mask_id)
        negatives.append(random_unseen(random, item_set, self.args.max_item))

        if len(sequence) < 2:
            masked_segment, pos_segment, neg_segment = sequence, sequence, sequence
        else:
            segment_length = random.randint(1, len(sequence) // 2)
            start = random.randint(0, len(sequence) - segment_length)
            negative_start = random.randint(0, len(self.long_sequence) - segment_length)
            negative = self.long_sequence[negative_start : negative_start + segment_length]
            positive = sequence[start : start + segment_length]
            masked_segment = sequence[:start] + [self.args.mask_id] * segment_length + sequence[start + segment_length :]
            pos_segment = [self.args.mask_id] * start + positive + [self.args.mask_id] * (len(sequence) - start - segment_length)
            neg_segment = [self.args.mask_id] * start + negative + [self.args.mask_id] * (len(sequence) - start - segment_length)

        def pad(values):
            return ([0] * (self.args.max_seq_length - len(values)) + values)[-self.args.max_seq_length :]

        pos_items = pad(sequence)
        attributes = []
        for item in pos_items:
            vector = [0] * self.args.attribute_size
            for attribute in self.args.item2attribute.get(str(item), []):
                vector[attribute] = 1
            attributes.append(vector)
        return tuple(
            torch.tensor(value, dtype=torch.long)
            for value in (attributes, pad(masked_items), pos_items, pad(negatives), pad(masked_segment), pad(pos_segment), pad(neg_segment))
        )


class StrictFinetuneDataset(Dataset):
    """Leave-one-out finetuning/evaluation dataset with explicit strict splits."""

    def __init__(self, args, raw_sequences, data_type, test_neg_items=None):
        if data_type not in {"train", "valid", "test"}:
            raise ValueError(f"Unsupported data type: {data_type}")
        self.args, self.raw_sequences, self.data_type = args, raw_sequences, data_type
        self.test_neg_items = test_neg_items

    def __len__(self):
        return len(self.raw_sequences)

    def __getitem__(self, user_id):
        sequence = self.raw_sequences[user_id]
        if self.data_type == "train":
            input_ids, target_pos, answer = sequence[:-3], sequence[1:-2], 0
        elif self.data_type == "valid":
            input_ids, target_pos, answer = sequence[:-2], sequence[1:-1], sequence[-2]
        else:
            input_ids, target_pos, answer = sequence[:-1], sequence[1:], sequence[-1]

        history = set(sequence)
        negatives = [random_unseen(random, history, self.args.max_item) for _ in input_ids]
        def pad(values):
            return ([0] * (self.args.max_seq_length - len(values)) + values)[-self.args.max_seq_length :]
        tensors = (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(pad(input_ids), dtype=torch.long),
            torch.tensor(pad(target_pos), dtype=torch.long),
            torch.tensor(pad(negatives), dtype=torch.long),
            torch.tensor([answer], dtype=torch.long),
        )
        if self.test_neg_items is not None:
            tensors += (torch.tensor(self.test_neg_items[user_id], dtype=torch.long),)
        return tensors
