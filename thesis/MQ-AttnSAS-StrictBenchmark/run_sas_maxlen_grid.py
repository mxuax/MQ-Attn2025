"""Retrain SAS family at the dataset-capped SASRec maxlen.

T=50 if max length <= 50, T=100 if max length <= 100, else T=200.
Does not overwrite T=50 runs: architecture_id includes -t{T} when T != 50.
Skip a job if results.json already exists. Do not mix with S3.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sas_context import architecture_id, batch_size_for, maxlen_for_dataset

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
HIDDEN = 128
WINDOWS = (2, 3, 5, 7, 10)
DATASETS = (
    "LastFM",
    "Amazon-Sports-Long-20-2core",
    "Amazon-Beauty-Long-20-2core",
    "Amazon-Toys-Long-10-2core",
    "ml-1m",
    "Amazon-Toys-Long-20-2core",
    "Yelp-Long-20",
    "Yelp-Long-20-3core",
    "Amazon-Sports-Long-15-2core",
    "Amazon-Beauty-Long-15-2core",
)


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def jobs_for(data_name: str, max_seq_length: int) -> list[tuple[str, list[str], str]]:
    out = [("sasrec", [], architecture_id("sasrec", HIDDEN, max_seq_length))]
    for queries in WINDOWS:
        out.append(
            (
                "sas_miq",
                ["--num_queries", str(queries)],
                architecture_id("sas_miq", HIDDEN, max_seq_length, queries),
            )
        )
    out.append(("gru4rec", [], architecture_id("gru4rec", HIDDEN, max_seq_length)))
    out.append(("srgnn", [], architecture_id("srgnn", HIDDEN, max_seq_length)))
    return out


def result_path(data_name: str, architecture: str) -> Path:
    return ROOT / "output" / "strict_matched_v1" / data_name / architecture / "results.json"


def main() -> None:
    for data_name in DATASETS:
        max_seq_length = maxlen_for_dataset(data_name)
        batch_size = batch_size_for(max_seq_length)
        print(
            f"[{stamp()}] {data_name} max_seq_length={max_seq_length} batch_size={batch_size}",
            flush=True,
        )
        for model, extra, architecture in jobs_for(data_name, max_seq_length):
            done = result_path(data_name, architecture)
            if done.exists():
                print(f"[{stamp()}] skip {data_name} {architecture}", flush=True)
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
                str(HIDDEN),
                "--max_seq_length",
                str(max_seq_length),
                "--batch_size",
                str(batch_size),
                *extra,
            ]
            print(f"[{stamp()}] start {' '.join(command)}", flush=True)
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                raise SystemExit(completed.returncode)
            print(f"[{stamp()}] done {data_name} {architecture}", flush=True)


if __name__ == "__main__":
    main()
