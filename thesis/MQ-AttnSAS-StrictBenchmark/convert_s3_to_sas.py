"""Convert S3 sequence files to SAS pair files (and the reverse for ml-1m)."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
STRICT = WORKSPACE / "MQ-AttnS3-StrictBenchmark"
S3_DATA = WORKSPACE / "MQ-AttnS3" / "data"
SAS_DATA = WORKSPACE / "MQ-AttnSAS" / "data"

DATASETS = {
    "LastFM": {
        "format": "sequence",
        "source": S3_DATA / "LastFM.txt",
        "candidate": STRICT / "output" / "strict_matched_v1" / "LastFM" / "sampled_99neg_manifest.json",
    },
    "Amazon-Sports-Long-20-2core": {
        "format": "sequence",
        "source": STRICT / "data" / "amazon_sports_long_20_2core" / "Amazon-Sports-Long-20-2core.txt",
        "candidate": STRICT
        / "output"
        / "amazon_sports_long20_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Sports-Long-20-2core"
        / "sampled_99neg_manifest.json",
    },
    "Amazon-Beauty-Long-20-2core": {
        "format": "sequence",
        "source": STRICT / "data" / "amazon_beauty_long_20_2core" / "Amazon-Beauty-Long-20-2core.txt",
        "candidate": STRICT
        / "output"
        / "amazon_beauty_long20_2core_s3official"
        / "strict_matched_v1"
        / "Amazon-Beauty-Long-20-2core"
        / "sampled_99neg_manifest.json",
    },
    "Amazon-Toys-Long-20-2core": {
        "format": "sequence",
        "source": STRICT / "data" / "amazon_toys_long_20_2core" / "Amazon-Toys-Long-20-2core.txt",
        "candidate": STRICT
        / "output"
        / "amazon_toys_long20_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Toys-Long-20-2core"
        / "sampled_99neg_manifest.json",
    },
    "Amazon-Toys-Long-10-2core": {
        "format": "sequence",
        "source": STRICT / "data" / "amazon_toys_long_10_2core" / "Amazon-Toys-Long-10-2core.txt",
        "candidate": STRICT
        / "output"
        / "amazon_toys_long10_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Toys-Long-10-2core"
        / "sampled_99neg_manifest.json",
    },
    "Amazon-Sports-Long-15-2core": {
        "format": "sequence",
        "source": STRICT / "data" / "amazon_sports_long_15_2core" / "Amazon-Sports-Long-15-2core.txt",
        "candidate": STRICT
        / "output"
        / "amazon_sports_long15_2core_s3aligned"
        / "strict_matched_v1"
        / "Amazon-Sports-Long-15-2core"
        / "sampled_99neg_manifest.json",
    },
    "Amazon-Beauty-Long-15-2core": {
        "format": "sequence",
        "source": STRICT / "data" / "amazon_beauty_long_15_2core" / "Amazon-Beauty-Long-15-2core.txt",
        "candidate": STRICT
        / "output"
        / "amazon_beauty_long15_2core_s3official"
        / "strict_matched_v1"
        / "Amazon-Beauty-Long-15-2core"
        / "sampled_99neg_manifest.json",
    },
    "Yelp-Long-20": {
        "format": "sequence",
        "source": STRICT / "data" / "yelp_long_20" / "Yelp-Long-20.txt",
        "candidate": STRICT / "output" / "strict_matched_v1" / "Yelp-Long-20" / "sampled_99neg_manifest.json",
    },
    "Yelp-Long-20-3core": {
        "format": "sequence",
        "source": STRICT / "data" / "yelp_long_20_3core" / "Yelp-Long-20-3core.txt",
        "candidate": STRICT
        / "output"
        / "diagnostics_yelp_long20_3core_h64_ft100"
        / "strict_matched_v1"
        / "Yelp-Long-20-3core"
        / "sampled_99neg_manifest.json",
    },
    "ml-1m": {
        "format": "pairs",
        "source": SAS_DATA / "ml-1m.txt",
        "candidate": None,
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_sequence_file(path: Path) -> list[tuple[int, list[int]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        user, *items = line.strip().split()
        sequence = [int(item) for item in items]
        if len(sequence) < 3:
            raise ValueError(f"{path} user {user} has fewer than 3 interactions.")
        rows.append((int(user), sequence))
    return rows


def parse_pair_file(path: Path) -> list[tuple[int, list[int]]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        user, item = line.strip().split()
        grouped[int(user)].append(int(item))
    rows = []
    for user in sorted(grouped):
        sequence = grouped[user]
        if len(sequence) < 3:
            raise ValueError(f"{path} user {user} has fewer than 3 interactions.")
        rows.append((user, sequence))
    return rows


def write_sequence_file(path: Path, rows: list[tuple[int, list[int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{user} " + " ".join(str(item) for item in sequence) + "\n" for user, sequence in rows),
        encoding="utf-8",
    )


def write_pair_file(path: Path, rows: list[tuple[int, list[int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{user} {item}\n" for user, sequence in rows for item in sequence),
        encoding="utf-8",
    )


def summarize(name: str, rows: list[tuple[int, list[int]]]) -> dict:
    lengths = [len(sequence) for _, sequence in rows]
    items = {item for _, sequence in rows for item in sequence}
    return {
        "dataset": name,
        "num_users": len(rows),
        "num_items": len(items),
        "num_interactions": sum(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "mean_length": round(sum(lengths) / len(lengths), 4),
        "max_user_id": max(user for user, _ in rows),
        "max_item_id": max(max(sequence) for _, sequence in rows),
    }


def convert_dataset(name: str, spec: dict, pair_dir: Path, sequence_dir: Path) -> dict:
    source = Path(spec["source"])
    if not source.exists():
        raise FileNotFoundError(source)
    if spec["format"] == "sequence":
        rows = parse_sequence_file(source)
    elif spec["format"] == "pairs":
        rows = parse_pair_file(source)
    else:
        raise ValueError(spec["format"])

    pair_path = pair_dir / f"{name}.txt"
    sequence_path = sequence_dir / f"{name}.txt"
    write_pair_file(pair_path, rows)
    write_sequence_file(sequence_path, rows)
    record = summarize(name, rows)
    record.update(
        {
            "source_path": str(source.resolve()),
            "source_sha256": sha256_file(source),
            "pair_path": str(pair_path.resolve()),
            "pair_sha256": sha256_file(pair_path),
            "sequence_path": str(sequence_path.resolve()),
            "sequence_sha256": sha256_file(sequence_path),
            "candidate_manifest": str(Path(spec["candidate"]).resolve()) if spec["candidate"] else None,
        }
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=str(ROOT / "data"))
    parser.add_argument("--datasets", nargs="+", default=None)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    pair_dir = output_dir / "pairs"
    sequence_dir = output_dir / "sequences"
    names = args.datasets or list(DATASETS)
    missing = [name for name in names if name not in DATASETS]
    if missing:
        raise SystemExit(f"Unknown datasets: {missing}")
    records = [convert_dataset(name, DATASETS[name], pair_dir, sequence_dir) for name in names]
    provenance_path = output_dir / "provenance.json"
    existing = []
    if args.datasets and provenance_path.exists():
        existing = json.loads(provenance_path.read_text(encoding="utf-8")).get("datasets", [])
        updated = {row["dataset"] for row in records}
        existing = [row for row in existing if row["dataset"] not in updated]
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Pair files are SAS-readable user-item interactions. "
            "Sequence files are the canonical leave-one-out input and preserve "
            "the S3 user/item IDs and order. Attributes are intentionally omitted: "
            "the SAS family re-tests Windowed MIQ inside SASRec, it does not "
            "compete with S3 absolute scores."
        ),
        "datasets": existing + records,
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
