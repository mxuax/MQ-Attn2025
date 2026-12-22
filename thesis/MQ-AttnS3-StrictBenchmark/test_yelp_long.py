"""CPU checks for deterministic Yelp-Long dataset construction."""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_yelp_long import DEFAULT_SOURCE_DIR, read_sequences, write_dataset


def assert_dataset_invariants(output_dir: Path, data_name: str, min_length: int, item_core: int):
    sequences = read_sequences(output_dir / f"{data_name}.txt")
    attributes = json.loads((output_dir / f"{data_name}_item2attributes.json").read_text(encoding="utf-8"))
    item_counts = Counter(item for items in sequences.values() for item in items)
    assert sequences, "Constructed dataset is empty."
    assert min(map(len, sequences.values())) >= min_length
    assert min(item_counts.values()) >= item_core
    assert list(sequences) == [str(index) for index in range(1, len(sequences) + 1)]
    assert set(item_counts) == set(range(1, max(item_counts) + 1))
    assert set(attributes) == {str(item) for item in item_counts}
    all_attributes = {attribute for values in attributes.values() for attribute in values}
    assert all(attribute >= 1 for attribute in all_attributes)
    if all_attributes:
        assert all_attributes == set(range(1, max(all_attributes) + 1))


def assert_train_prefix_core(output_dir: Path, data_name: str, item_core: int):
    sequences = read_sequences(output_dir / f"{data_name}.txt")
    prefix_counts = Counter(item for items in sequences.values() for item in items[:-2])
    retained_items = {item for items in sequences.values() for item in items}
    assert set(prefix_counts) == retained_items
    assert min(prefix_counts.values()) >= item_core


def main():
    data_name, min_length, item_core = "Yelp-Long-20", 20, 5
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        first_manifest = write_dataset(
            DEFAULT_SOURCE_DIR / "Yelp.txt",
            DEFAULT_SOURCE_DIR / "Yelp_item2attributes.json",
            Path(first),
            data_name,
            min_length,
            item_core,
        )
        second_manifest = write_dataset(
            DEFAULT_SOURCE_DIR / "Yelp.txt",
            DEFAULT_SOURCE_DIR / "Yelp_item2attributes.json",
            Path(second),
            data_name,
            min_length,
            item_core,
        )
        assert_dataset_invariants(Path(first), data_name, min_length, item_core)
        assert first_manifest["final_statistics"] == second_manifest["final_statistics"]
        assert first_manifest["id_mapping_sha256"] == second_manifest["id_mapping_sha256"]
        assert first_manifest["output"]["data_sha256"] == second_manifest["output"]["data_sha256"]
        assert first_manifest["output"]["attributes_sha256"] == second_manifest["output"]["attributes_sha256"]
        assert first_manifest["final_statistics"]["users"] == 452
        assert first_manifest["final_statistics"]["items"] == 1480
        assert first_manifest["final_statistics"]["actions"] == 13992
    with tempfile.TemporaryDirectory() as prefix_output:
        prefix_manifest = write_dataset(
            DEFAULT_SOURCE_DIR / "Yelp.txt",
            DEFAULT_SOURCE_DIR / "Yelp_item2attributes.json",
            Path(prefix_output),
            "Yelp-Long-20-PrefixCore",
            min_length,
            item_core,
            "train_prefix",
        )
        assert_dataset_invariants(Path(prefix_output), "Yelp-Long-20-PrefixCore", min_length, item_core)
        assert_train_prefix_core(Path(prefix_output), "Yelp-Long-20-PrefixCore", item_core)
        assert prefix_manifest["construction"]["core_scope"] == "train_prefix"
    print("Yelp-Long construction smoke test passed.")


if __name__ == "__main__":
    main()
