"""Build a deterministic long-history Yelp subset from S3-Rec's Yelp artifact.

The source ``Yelp.txt`` is the released S3-Rec output: interactions were
timestamp-ordered and globally 5-core filtered upstream.  This builder applies
a second, *subset-local* iterative item core after selecting long histories.
It never fabricates timestamps or reorders interactions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = ROOT.parent / "CIKM2020-S3Rec-master" / "data"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "yelp_long_20"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(value) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def read_sequences(path: Path) -> dict[str, list[int]]:
    """Load a S3-Rec ``user item ...`` file without changing its order."""
    sequences: dict[str, list[int]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"{path}:{line_number} does not contain a user and item.")
        user_id, items = parts[0], [int(item) for item in parts[1:]]
        if user_id in sequences:
            raise ValueError(f"Duplicate user ID {user_id!r} in {path}.")
        sequences[user_id] = items
    return sequences


def sequence_statistics(sequences: dict[str, list[int]]) -> dict:
    """Return deterministic sequence, catalog, and repetition statistics."""
    lengths = sorted(len(items) for items in sequences.values())
    if not lengths:
        return {
            "users": 0, "items": 0, "actions": 0, "mean_length": None,
            "median_length": None, "p75_length": None, "p90_length": None,
            "p95_length": None, "min_length": None, "max_length": None,
            "users_with_repeated_item": 0,
        }

    def percentile(probability: float) -> int:
        return lengths[round((len(lengths) - 1) * probability)]

    return {
        "users": len(sequences),
        "items": len({item for items in sequences.values() for item in items}),
        "actions": sum(lengths),
        "mean_length": sum(lengths) / len(lengths),
        "median_length": percentile(0.50),
        "p75_length": percentile(0.75),
        "p90_length": percentile(0.90),
        "p95_length": percentile(0.95),
        "min_length": lengths[0],
        "max_length": lengths[-1],
        "users_with_repeated_item": sum(len(set(items)) < len(items) for items in sequences.values()),
    }


def filter_long_item_core(
    source_sequences: dict[str, list[int]], min_length: int, item_core: int
) -> tuple[dict[str, list[int]], list[dict]]:
    """Select long users then jointly enforce item-core and long-history rules."""
    if min_length < 3:
        raise ValueError("min_length must be at least 3 for leave-two-out evaluation.")
    if item_core < 1:
        raise ValueError("item_core must be at least one.")

    active = {user: items[:] for user, items in source_sequences.items() if len(items) >= min_length}
    rounds = [{"round": 0, "stage": "length_selection", **sequence_statistics(active)}]
    iteration = 0
    while True:
        iteration += 1
        item_counts = Counter(item for items in active.values() for item in items)
        after_item_filter = {
            user: [item for item in items if item_counts[item] >= item_core]
            for user, items in active.items()
        }
        next_active = {
            user: items for user, items in after_item_filter.items() if len(items) >= min_length
        }
        rounds.append({"round": iteration, "stage": "after_item_core_and_length", **sequence_statistics(next_active)})
        if next_active == active:
            return next_active, rounds
        active = next_active


def filter_long_train_prefix_core(
    source_sequences: dict[str, list[int]], min_length: int, item_core: int
) -> tuple[dict[str, list[int]], list[dict]]:
    """Enforce item core using only the eventual leave-two-out training prefixes.

    Items are removed from the complete sequence when they lack sufficient
    support in ``items[:-2]`` across active users. The iteration is required
    because item removal changes both prefixes and terminal held-out events.
    At convergence, every retained catalogue item—including each new terminal
    target—has global support in the strict training prefixes.
    """
    if min_length < 3:
        raise ValueError("min_length must be at least 3 for leave-two-out evaluation.")
    if item_core < 1:
        raise ValueError("item_core must be at least one.")

    active = {user: items[:] for user, items in source_sequences.items() if len(items) >= min_length}
    rounds = [{"round": 0, "stage": "length_selection", **sequence_statistics(active)}]
    iteration = 0
    while True:
        iteration += 1
        prefix_counts = Counter(item for items in active.values() for item in items[:-2])
        eligible_items = {item for item, count in prefix_counts.items() if count >= item_core}
        after_item_filter = {
            user: [item for item in items if item in eligible_items]
            for user, items in active.items()
        }
        next_active = {
            user: items for user, items in after_item_filter.items() if len(items) >= min_length
        }
        rounds.append(
            {
                "round": iteration,
                "stage": "after_train_prefix_core_and_length",
                **sequence_statistics(next_active),
            }
        )
        if next_active == active:
            return next_active, rounds
        active = next_active


def remap_sequences(
    sequences: dict[str, list[int]]
) -> tuple[dict[str, list[int]], dict[int, int], dict[str, str]]:
    """Contiguously map source users/items in their stable source encounter order."""
    item_mapping: dict[int, int] = {}
    user_mapping: dict[str, str] = {}
    remapped: dict[str, list[int]] = {}
    for user_index, (source_user, items) in enumerate(sequences.items(), start=1):
        mapped_user = str(user_index)
        user_mapping[source_user] = mapped_user
        mapped_items = []
        for item in items:
            item_mapping.setdefault(item, len(item_mapping) + 1)
            mapped_items.append(item_mapping[item])
        remapped[mapped_user] = mapped_items
    return remapped, item_mapping, user_mapping


def remap_attributes(source_attributes: dict, item_mapping: dict[int, int]) -> tuple[dict[str, list[int]], dict[int, int]]:
    """Keep attributes of retained items and give retained attribute IDs a dense range."""
    retained_attributes = sorted(
        {
            int(attribute)
            for source_item in item_mapping
            for attribute in source_attributes.get(str(source_item), [])
        }
    )
    attribute_mapping = {attribute: index for index, attribute in enumerate(retained_attributes, start=1)}
    attributes = {
        str(mapped_item): [attribute_mapping[int(attribute)] for attribute in source_attributes.get(str(source_item), [])]
        for source_item, mapped_item in item_mapping.items()
    }
    return attributes, attribute_mapping


def write_dataset(
    source_data: Path,
    source_attributes: Path,
    output_dir: Path,
    data_name: str,
    min_length: int,
    item_core: int,
    core_scope: str = "full_history",
    source_description: str = "Released S3-Rec Yelp artifact; upstream pipeline timestamp-orders interactions.",
) -> dict:
    """Build a deterministic long-history dataset and its provenance manifest."""
    source_sequences = read_sequences(source_data)
    attributes = json.loads(source_attributes.read_text(encoding="utf-8"))
    filters = {
        "full_history": filter_long_item_core,
        "train_prefix": filter_long_train_prefix_core,
    }
    if core_scope not in filters:
        raise ValueError(f"Unsupported core scope: {core_scope!r}")
    filtered, filter_rounds = filters[core_scope](source_sequences, min_length, item_core)
    if not filtered:
        raise ValueError("The requested long-history filtering produced no users.")

    remapped, item_mapping, user_mapping = remap_sequences(filtered)
    remapped_attributes, attribute_mapping = remap_attributes(attributes, item_mapping)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"{data_name}.txt"
    attribute_path = output_dir / f"{data_name}_item2attributes.json"
    manifest_path = output_dir / f"{data_name}_manifest.json"
    data_path.write_text(
        "".join(f"{user} {' '.join(map(str, items))}\n" for user, items in remapped.items()),
        encoding="utf-8",
    )
    attribute_path.write_text(json.dumps(remapped_attributes, sort_keys=True), encoding="utf-8")

    manifest = {
        "dataset": data_name,
        "source": {
            "data_path": str(source_data.resolve()),
            "data_sha256": sha256_file(source_data),
            "attributes_path": str(source_attributes.resolve()),
            "attributes_sha256": sha256_file(source_attributes),
            "source_description": source_description,
        },
        "construction": {
            "selection_rule": f"source sequence length >= {min_length}",
            "item_core": item_core,
            "core_scope": core_scope,
            "post_filter_user_length_rule": f"sequence length >= {min_length}",
            "filter_order": (
                "select long users -> iteratively remove items below "
                f"{core_scope} item core -> remove users below length threshold"
            ),
            "filter_rounds": filter_rounds,
            "retains_duplicate_interactions": True,
        },
        "final_statistics": sequence_statistics(remapped),
        "id_mapping_sha256": {
            "source_to_output_users": sha256_json(user_mapping),
            "source_to_output_items": sha256_json(item_mapping),
            "source_to_output_attributes": sha256_json(attribute_mapping),
        },
        "output": {
            "data_path": str(data_path.resolve()),
            "data_sha256": sha256_file(data_path),
            "attributes_path": str(attribute_path.resolve()),
            "attributes_sha256": sha256_file(attribute_path),
            "max_item_id": len(item_mapping),
            "max_attribute_id": len(attribute_mapping),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Build an auditable Yelp long-history subset.")
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data_name", default="Yelp-Long-20")
    parser.add_argument("--min_length", type=int, default=20)
    parser.add_argument("--item_core", type=int, default=5)
    parser.add_argument("--core_scope", choices=("full_history", "train_prefix"), default="full_history")
    return parser.parse_args()


def main():
    args = parse_args()
    manifest = write_dataset(
        args.source_dir / "Yelp.txt",
        args.source_dir / "Yelp_item2attributes.json",
        args.output_dir,
        args.data_name,
        args.min_length,
        args.item_core,
        args.core_scope,
    )
    print(json.dumps(manifest["final_statistics"], sort_keys=True))
    print(f"manifest={args.output_dir / (args.data_name + '_manifest.json')}")


if __name__ == "__main__":
    main()
