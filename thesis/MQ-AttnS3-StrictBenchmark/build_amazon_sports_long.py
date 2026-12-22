"""Build the registered long-history Amazon Sports subset from S3-Rec files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_yelp_long import write_dataset


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = ROOT.parent / "CIKM2020-S3Rec-master" / "data"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "amazon_sports_long_20_2core"


def parse_args():
    parser = argparse.ArgumentParser(description="Build an auditable Amazon Sports long-history subset.")
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data_name", default="Amazon-Sports-Long-20-2core")
    parser.add_argument("--min_length", type=int, default=20)
    parser.add_argument("--item_core", type=int, default=2)
    parser.add_argument("--core_scope", choices=("full_history", "train_prefix"), default="full_history")
    return parser.parse_args()


def main():
    args = parse_args()
    manifest = write_dataset(
        args.source_dir / "Sports_and_Outdoors.txt",
        args.source_dir / "Sports_and_Outdoors_item2attributes.json",
        args.output_dir,
        args.data_name,
        args.min_length,
        args.item_core,
        args.core_scope,
        source_description=(
            "Released S3-Rec Amazon Sports_and_Outdoors artifact; "
            "upstream pipeline timestamp-orders interactions."
        ),
    )
    print(json.dumps(manifest["final_statistics"], sort_keys=True))
    print(f"manifest={args.output_dir / (args.data_name + '_manifest.json')}")


if __name__ == "__main__":
    main()
