"""Serial SAS-family grids: SASRec then Windowed MIQ q2/q3/q5.

Skip a job if results.json already exists. Do not mix these scores with S3.
Toys Long-10 is the S3-aligned Toys dataset; Long-20 is not in the default list.
Context length follows sas_context: T=50/100/200 from the file's max length.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sas_context import architecture_id, batch_size_for, maxlen_for_dataset

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
DEFAULT_DATASETS = (
    "LastFM",
    "Amazon-Sports-Long-20-2core",
    "Amazon-Beauty-Long-20-2core",
    "Amazon-Toys-Long-10-2core",
    "Yelp-Long-20",
    "Yelp-Long-20-3core",
)
WINDOWS = (2, 3, 5)


def jobs_for(data_name: str, hidden_size: int, max_seq_length: int) -> list[tuple[str, list[str], str]]:
    jobs = [("sasrec", [], architecture_id("sasrec", hidden_size, max_seq_length))]
    for queries in WINDOWS:
        jobs.append(
            (
                "sas_miq",
                ["--num_queries", str(queries)],
                architecture_id("sas_miq", hidden_size, max_seq_length, queries),
            )
        )
    return [(data_name, model, extra, arch) for model, extra, arch in jobs]


def result_path(data_name: str, architecture: str) -> Path:
    return ROOT / "output" / "strict_matched_v1" / data_name / architecture / "results.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--hidden_size", type=int, nargs="+", default=[128])
    args = parser.parse_args()
    for hidden_size in args.hidden_size:
        for data_name in args.datasets:
            max_seq_length = maxlen_for_dataset(data_name)
            batch_size = batch_size_for(max_seq_length)
            for _, model, extra, architecture in jobs_for(data_name, hidden_size, max_seq_length):
                done = result_path(data_name, architecture)
                stamp = datetime.now(timezone.utc).isoformat()
                if done.exists():
                    print(f"[{stamp}] skip {data_name} {architecture}", flush=True)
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
                    str(hidden_size),
                    "--max_seq_length",
                    str(max_seq_length),
                    "--batch_size",
                    str(batch_size),
                    *extra,
                ]
                print(f"[{stamp}] start {' '.join(command)}", flush=True)
                completed = subprocess.run(command, check=False)
                if completed.returncode != 0:
                    raise SystemExit(completed.returncode)
                print(
                    f"[{datetime.now(timezone.utc).isoformat()}] done {data_name} {architecture}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
