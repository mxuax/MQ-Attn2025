"""Serial LastFM SAS+MIQ remaining windows: q2 then q5."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def main() -> None:
    for queries in (2, 5):
        command = [
            PYTHON,
            str(ROOT / "run_item_baseline.py"),
            "--model",
            "sas_miq",
            "--data_name",
            "LastFM",
            "--num_queries",
            str(queries),
        ]
        print("Running", " ".join(command), flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
