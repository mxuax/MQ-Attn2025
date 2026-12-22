"""Train SAS+MIQ m=7 then m=10 on the remaining SAS portability files.

Registered protocol: h128, dataset-capped SASRec maxlen, CCE, patience 10,
seed 42, full-sort with history mask. Skip if results.json exists.
Do not mix these scores with S3. Do not start Long-15.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sas_context import architecture_id, batch_size_for, maxlen_for_dataset

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
WINDOWS = (7, 10)
HIDDEN = 128
DATASETS = (
    "LastFM",
    "Amazon-Sports-Long-20-2core",
    "Amazon-Beauty-Long-20-2core",
    "Amazon-Toys-Long-10-2core",
)


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def result_path(data_name: str, num_queries: int, max_seq_length: int) -> Path:
    arch = architecture_id("sas_miq", HIDDEN, max_seq_length, num_queries)
    return ROOT / "output" / "strict_matched_v1" / data_name / arch / "results.json"


def main() -> None:
    for data_name in DATASETS:
        max_seq_length = maxlen_for_dataset(data_name)
        batch_size = batch_size_for(max_seq_length)
        for queries in WINDOWS:
            done = result_path(data_name, queries, max_seq_length)
            if done.exists():
                print(f"[{stamp()}] skip {data_name} {done.parent.name}", flush=True)
                continue
            command = [
                PYTHON,
                "-u",
                str(ROOT / "run_item_baseline.py"),
                "--model",
                "sas_miq",
                "--data_name",
                data_name,
                "--hidden_size",
                str(HIDDEN),
                "--max_seq_length",
                str(max_seq_length),
                "--batch_size",
                str(batch_size),
                "--num_queries",
                str(queries),
            ]
            print(f"[{stamp()}] start {' '.join(command)}", flush=True)
            completed = subprocess.run(command, cwd=ROOT, check=False)
            if completed.returncode != 0:
                raise SystemExit(completed.returncode)
            print(f"[{stamp()}] done {data_name} {done.parent.name}", flush=True)
            if done.exists():
                payload = json.loads(done.read_text(encoding="utf-8"))
                full_sort = payload.get("full_sort", {})
                print(
                    f"[{stamp()}] {data_name} q{queries} HIT@10={full_sort.get('hit@10')} "
                    f"NDCG@10={full_sort.get('ndcg@10')}",
                    flush=True,
                )
    print(f"[{stamp()}] SAS extra-window grid complete", flush=True)


if __name__ == "__main__":
    main()
