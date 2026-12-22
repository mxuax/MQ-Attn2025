"""Train and evaluate ml-1m under the SAS-family protocol (h128)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def main() -> None:
    commands = [
        [PYTHON, "-u", str(ROOT / "run_sas_family_grid.py"), "--datasets", "ml-1m", "--hidden_size", "128"],
        [
            PYTHON,
            "-u",
            str(ROOT / "run_item_baseline.py"),
            "--model",
            "gru4rec",
            "--data_name",
            "ml-1m",
            "--hidden_size",
            "128",
        ],
        [
            PYTHON,
            "-u",
            str(ROOT / "run_item_baseline.py"),
            "--model",
            "srgnn",
            "--data_name",
            "ml-1m",
            "--hidden_size",
            "128",
        ],
    ]
    for command in commands:
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
