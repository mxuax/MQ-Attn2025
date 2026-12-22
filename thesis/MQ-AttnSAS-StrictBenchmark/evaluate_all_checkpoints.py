"""Re-evaluate every saved SAS-family checkpoint with HIT/NDCG@{1,5,10,20}."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
OUTPUT = ROOT / "output" / "strict_matched_v1"


def main() -> None:
    jobs = []
    for run_dir in sorted(OUTPUT.glob("*/*")):
        if not run_dir.is_dir():
            continue
        config_path = run_dir / "config.json"
        best_path = run_dir / "best.pt"
        if not config_path.exists() or not best_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("smoke"):
            continue
        command = [
            PYTHON,
            "-u",
            str(ROOT / "run_item_baseline.py"),
            "--eval_only",
            "--model",
            str(config["model"]),
            "--data_name",
            str(config["data_name"]),
            "--hidden_size",
            str(config["hidden_size"]),
        ]
        if config["model"] == "sas_miq":
            command.extend(["--num_queries", str(config.get("num_queries", 3))])
        jobs.append((run_dir.name, command))

    print(f"[{datetime.now(timezone.utc).isoformat()}] {len(jobs)} checkpoints to evaluate", flush=True)
    for architecture, command in jobs:
        stamp = datetime.now(timezone.utc).isoformat()
        print(f"[{stamp}] eval {architecture} :: {' '.join(command)}", flush=True)
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
