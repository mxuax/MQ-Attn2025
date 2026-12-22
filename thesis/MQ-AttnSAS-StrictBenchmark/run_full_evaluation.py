"""Full SAS-family evaluation: re-eval checkpoints, then GRU4Rec/SRGNN h128."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def main() -> None:
    scripts = (
        ROOT / "evaluate_all_checkpoints.py",
        ROOT / "run_gru_srgnn_grid.py",
    )
    for script in scripts:
        completed = subprocess.run([PYTHON, "-u", str(script)], check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
