"""CPU checks for deterministic Amazon Beauty long-history construction."""

from __future__ import annotations

import tempfile
from pathlib import Path

from build_yelp_long import read_sequences, write_dataset
from test_yelp_long import assert_dataset_invariants


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT.parent / "CIKM2020-S3Rec-master" / "data"
DATA_NAME, MIN_LENGTH, ITEM_CORE = "Amazon-Beauty-Long-20-2core", 20, 2
SOURCE_DESCRIPTION = (
    "Released S3-Rec Amazon Beauty artifact; "
    "upstream pipeline timestamp-orders interactions."
)


def build(output_dir: Path):
    return write_dataset(
        SOURCE_DIR / "Beauty.txt",
        SOURCE_DIR / "Beauty_item2attributes.json",
        output_dir,
        DATA_NAME,
        MIN_LENGTH,
        ITEM_CORE,
        source_description=SOURCE_DESCRIPTION,
    )


def main():
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        first_manifest, second_manifest = build(Path(first)), build(Path(second))
        assert_dataset_invariants(Path(first), DATA_NAME, MIN_LENGTH, ITEM_CORE)
        assert first_manifest["final_statistics"] == second_manifest["final_statistics"]
        assert first_manifest["id_mapping_sha256"] == second_manifest["id_mapping_sha256"]
        assert first_manifest["output"]["data_sha256"] == second_manifest["output"]["data_sha256"]
        assert first_manifest["output"]["attributes_sha256"] == second_manifest["output"]["attributes_sha256"]
        assert first_manifest["final_statistics"]["users"] == 957
        assert first_manifest["final_statistics"]["items"] == 4411
        assert first_manifest["final_statistics"]["actions"] == 32625
        assert first_manifest["construction"]["core_scope"] == "full_history"
        assert first_manifest["source"]["source_description"] == SOURCE_DESCRIPTION
        assert min(map(len, read_sequences(Path(first) / f"{DATA_NAME}.txt").values())) == MIN_LENGTH
    print("Amazon Beauty long-history construction smoke test passed.")


if __name__ == "__main__":
    main()
