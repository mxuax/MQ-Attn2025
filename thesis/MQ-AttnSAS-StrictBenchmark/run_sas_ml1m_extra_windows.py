"""Train SAS+MIQ MovieLens-1M m=7 then m=10 under the registered protocol.

Same as the existing SAS family jobs: h128, T=50, CCE, patience 10, seed 42,
full-sort with history mask. Skip a job if results.json already exists.
Do not mix these scores with S3 or with the earlier SASRec-BCE draft.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
WINDOWS = (7, 10)
DATA_NAME = "ml-1m"
HIDDEN = 128


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def result_path(num_queries: int) -> Path:
    arch = f"sas_miq_q{num_queries}-h{HIDDEN}-seed42"
    return ROOT / "output" / "strict_matched_v1" / DATA_NAME / arch / "results.json"


def main() -> None:
    for queries in WINDOWS:
        done = result_path(queries)
        if done.exists():
            print(f"[{stamp()}] skip {done.parent.name}", flush=True)
            continue
        command = [
            PYTHON,
            "-u",
            str(ROOT / "run_item_baseline.py"),
            "--model",
            "sas_miq",
            "--data_name",
            DATA_NAME,
            "--hidden_size",
            str(HIDDEN),
            "--num_queries",
            str(queries),
        ]
        print(f"[{stamp()}] start {' '.join(command)}", flush=True)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
        print(f"[{stamp()}] done {done.parent.name}", flush=True)
        if done.exists():
            payload = json.loads(done.read_text(encoding="utf-8"))
            full_sort = payload.get("full_sort") or payload.get("test_full_sort") or payload
            print(f"[{stamp()}] metrics {done.parent.name}: {json.dumps(full_sort, default=str)[:800]}", flush=True)


if __name__ == "__main__":
    main()
