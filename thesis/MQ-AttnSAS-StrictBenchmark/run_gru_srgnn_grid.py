"""Train GRU4Rec and SRGNN on the S3-aligned SAS datasets at h128."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sas_context import architecture_id, batch_size_for, maxlen_for_dataset

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
DATASETS = (
    "LastFM",
    "Amazon-Sports-Long-20-2core",
    "Amazon-Beauty-Long-20-2core",
    "Amazon-Toys-Long-10-2core",
    "Yelp-Long-20",
    "Yelp-Long-20-3core",
    "ml-1m",
)
MODELS = ("gru4rec", "srgnn")


def result_path(data_name: str, model: str, max_seq_length: int) -> Path:
    arch = architecture_id(model, 128, max_seq_length)
    return ROOT / "output" / "strict_matched_v1" / data_name / arch / "results.json"


def main() -> None:
    for data_name in DATASETS:
        max_seq_length = maxlen_for_dataset(data_name)
        batch_size = batch_size_for(max_seq_length)
        for model in MODELS:
            done = result_path(data_name, model, max_seq_length)
            stamp = datetime.now(timezone.utc).isoformat()
            if done.exists():
                print(f"[{stamp}] skip {data_name} {done.parent.name}", flush=True)
                continue
            command = [
                PYTHON,
                "-u",
                str(ROOT / "run_item_baseline.py"),
                "--model",
                model,
                "--data_name",
                data_name,
                "--hidden_size",
                "128",
                "--max_seq_length",
                str(max_seq_length),
                "--batch_size",
                str(batch_size),
            ]
            print(f"[{stamp}] start {' '.join(command)}", flush=True)
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                raise SystemExit(completed.returncode)
            print(
                f"[{datetime.now(timezone.utc).isoformat()}] done {data_name} {done.parent.name}",
                flush=True,
            )


if __name__ == "__main__":
    main()
