"""Compare strict-pretraining data scale for two sequential datasets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from strict_data import load_strict_splits


def percentiles(values: list[int]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "min": int(min(values)),
        "max": int(max(values)),
    }


def summarize(data_file: Path, attributes_file: Path, maxlen: int, batch_sizes: list[int]) -> dict:
    _, raw_sequences, train_sequences, max_item = load_strict_splits(data_file)
    raw_lengths = [len(sequence) for sequence in raw_sequences]
    train_lengths = [len(sequence) for sequence in train_sequences]
    prefix_examples = sum(min(length, maxlen) for length in train_lengths)
    item_counts = Counter(item for sequence in train_sequences for item in sequence)
    attributes = json.loads(attributes_file.read_text(encoding="utf-8"))
    attribute_cardinalities = [len(attributes.get(str(item), [])) for item in range(1, max_item + 1)]

    return {
        "data_file": str(data_file.resolve()),
        "users": len(raw_sequences),
        "real_items": max_item,
        "raw_interactions": sum(raw_lengths),
        "strict_train_interactions": sum(train_lengths),
        "raw_sequence_length": percentiles(raw_lengths),
        "strict_train_sequence_length": percentiles(train_lengths),
        "pretrain_prefix_examples_per_epoch": prefix_examples,
        "pretrain_batches_per_epoch": {
            str(batch_size): int(np.ceil(prefix_examples / batch_size)) for batch_size in batch_sizes
        },
        "pretrain_optimizer_updates": {
            f"{epochs}_epochs_batch_{batch_size}": int(np.ceil(prefix_examples / batch_size)) * epochs
            for epochs in (100, 300, 700)
            for batch_size in batch_sizes
        },
        "train_item_frequency": percentiles(list(item_counts.values())),
        "items_observed_in_strict_train": len(item_counts),
        "repeat_interactions": sum(len(sequence) - len(set(sequence)) for sequence in raw_sequences),
        "users_with_repeated_item": sum(len(sequence) != len(set(sequence)) for sequence in raw_sequences),
        "attribute_cardinality_per_item": percentiles(attribute_cardinalities),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lastfm_data", type=Path, required=True)
    parser.add_argument("--lastfm_attributes", type=Path, required=True)
    parser.add_argument("--yelp_data", type=Path, required=True)
    parser.add_argument("--yelp_attributes", type=Path, required=True)
    parser.add_argument("--maxlen", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "protocol": "strict_dataset_scale_audit_v1",
        "maxlen": args.maxlen,
        "LastFM": summarize(args.lastfm_data, args.lastfm_attributes, args.maxlen, [100, 256]),
        "Yelp-Long-20": summarize(args.yelp_data, args.yelp_attributes, args.maxlen, [100, 256]),
    }
    report["comparisons"] = {
        "yelp_to_lastfm_prefix_examples_ratio": (
            report["Yelp-Long-20"]["pretrain_prefix_examples_per_epoch"]
            / report["LastFM"]["pretrain_prefix_examples_per_epoch"]
        ),
        "yelp_to_lastfm_users_ratio": report["Yelp-Long-20"]["users"] / report["LastFM"]["users"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
