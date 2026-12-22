"""Train MovieLens-1M SAS family at maxlen 200.

Does not overwrite the registered T=50 runs: architecture_id includes -t200.
Skip a job if results.json already exists. Full-sort evaluation is written
by run_item_baseline.py as usual. Do not mix these scores with T=50 or S3.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
DATA_NAME = "ml-1m"
HIDDEN = 128
MAXLEN = 200
BATCH = 128
WINDOWS = (2, 3, 5, 7, 10)


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def architecture_id(model: str, num_queries: int | None = None) -> str:
    if model == "sas_miq":
        return f"sas_miq_q{num_queries}-h{HIDDEN}-t{MAXLEN}-seed42"
    return f"{model}-h{HIDDEN}-t{MAXLEN}-seed42"


def jobs() -> list[tuple[str, list[str], str]]:
    out = [("sasrec", [], architecture_id("sasrec"))]
    for queries in WINDOWS:
        out.append(("sas_miq", ["--num_queries", str(queries)], architecture_id("sas_miq", queries)))
    out.append(("gru4rec", [], architecture_id("gru4rec")))
    out.append(("srgnn", [], architecture_id("srgnn")))
    return out


def result_path(architecture: str) -> Path:
    return ROOT / "output" / "strict_matched_v1" / DATA_NAME / architecture / "results.json"


def main() -> None:
    for model, extra, architecture in jobs():
        done = result_path(architecture)
        if done.exists():
            print(f"[{stamp()}] skip {architecture}", flush=True)
            continue
        command = [
            PYTHON,
            "-u",
            str(ROOT / "run_item_baseline.py"),
            "--model",
            model,
            "--data_name",
            DATA_NAME,
            "--hidden_size",
            str(HIDDEN),
            "--max_seq_length",
            str(MAXLEN),
            "--batch_size",
            str(BATCH),
            *extra,
        ]
        print(f"[{stamp()}] start {' '.join(command)}", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)
        print(f"[{stamp()}] done {architecture}", flush=True)


if __name__ == "__main__":
    main()
