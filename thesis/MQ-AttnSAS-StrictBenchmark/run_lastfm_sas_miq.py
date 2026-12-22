"""Serial LastFM SAS-family run: SASRec then SAS+WindowedMIQ q3."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
JOBS = (
    ("sasrec", []),
    ("sas_miq", ["--num_queries", "3"]),
)


def main() -> None:
    for model, extra in JOBS:
        command = [
            PYTHON,
            str(ROOT / "run_item_baseline.py"),
            "--model",
            model,
            "--data_name",
            "LastFM",
            *extra,
        ]
        print("Running", " ".join(command), flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
