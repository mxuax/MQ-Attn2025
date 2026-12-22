"""CPU re-score of frozen ML-1M checkpoints under original SASRec evaluation.

Kang and McAuley (SASRec) rank the test item against 100 uniformly drawn
negatives. Their loop uses rated = train items union {0}, so the validation
item can appear as a negative; the positive can also be redrawn. This script
keeps the train-only rated set, but rejects already-drawn IDs (including the
positive) so each user has 101 unique candidates. One seed-42 draw is shared
across SASRec / Windowed MIQ / GRU4Rec / SRGNN.

Does not use the GPU. Does not retrain.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path(__file__).resolve().parent
STRICT = ROOT.parent / "MQ-AttnS3-StrictBenchmark"
sys.path[:0] = [str(ROOT), str(STRICT)]

from models import model_for
from strict_data import StrictFinetuneDataset, load_strict_splits
from strict_evaluator import evaluate, manifest_hash

ML1M = ROOT / "output" / "strict_matched_v1" / "ml-1m"
DATA_FILE = ROOT / "data" / "sequences" / "ml-1m.txt"
MANIFEST_PATH = ML1M / "sasrec_original_100neg_manifest.json"
SUMMARY_PATH = ML1M / "sasrec_original_100neg_summary.json"
NEGATIVE_COUNT = 100
SEED = 42

RUNS = (
    ("sasrec", "sasrec-h128-seed42", 3),
    ("sas_miq", "sas_miq_q2-h128-seed42", 2),
    ("sas_miq", "sas_miq_q3-h128-seed42", 3),
    ("sas_miq", "sas_miq_q5-h128-seed42", 5),
    ("sas_miq", "sas_miq_q7-h128-seed42", 7),
    ("sas_miq", "sas_miq_q10-h128-seed42", 10),
    ("gru4rec", "gru4rec-h128-seed42", 3),
    ("srgnn", "srgnn-h128-seed42", 3),
)


def build_original_sasrec_manifest(raw_sequences, max_item, seed=SEED):
    """1 positive + 100 train-unseen negatives; valid item may be sampled."""
    rng = np.random.default_rng(seed)
    records = []
    for user_id, sequence in enumerate(raw_sequences):
        positive = sequence[-1]
        rated = set(sequence[:-2]) | {0, positive}
        pool = np.array([item for item in range(1, max_item + 1) if item not in rated], dtype=np.int64)
        if pool.size < NEGATIVE_COUNT:
            raise ValueError(f"User {user_id} lacks {NEGATIVE_COUNT} SASRec-style negatives.")
        negatives = rng.choice(pool, NEGATIVE_COUNT, replace=False).tolist()
        records.append(
            {
                "user_id": user_id,
                "positive": positive,
                "negatives": negatives,
                "valid_item": sequence[-2],
                "valid_in_negatives": int(sequence[-2] in negatives),
            }
        )
    return {
        "protocol": "sasrec_original_100neg",
        "source": "Kang and McAuley SASRec evaluate(): 1 pos + 100 uniform negatives; rated=train union {0}",
        "hygiene": "already-drawn IDs including the positive are rejected; one seed-42 draw is shared across models",
        "seed": seed,
        "negative_count": NEGATIVE_COUNT,
        "users": records,
    }


def load_args(run_dir: Path, model: str, num_queries: int, max_item: int) -> SimpleNamespace:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config["model"] = model
    config["num_queries"] = num_queries
    config["max_item"] = max_item
    config["item_size"] = max_item + 2
    config["attribute_size"] = 1
    config["item2attribute"] = {}
    config["no_cuda"] = True
    config["cuda_condition"] = False
    config["device"] = torch.device("cpu")
    config["model_name"] = {
        "sasrec": "SASRec",
        "sas_miq": "SASRecWindowedMIQ",
        "gru4rec": "GRU4Rec",
        "srgnn": "SRGNN",
    }[model]
    return SimpleNamespace(**config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    user_ids, raw_sequences, _train, max_item = load_strict_splits(DATA_FILE)
    del user_ids
    if MANIFEST_PATH.exists():
        candidates = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(f"reusing {MANIFEST_PATH}", flush=True)
    else:
        candidates = build_original_sasrec_manifest(raw_sequences, max_item)
        MANIFEST_PATH.write_text(json.dumps(candidates, indent=2), encoding="utf-8")
        print(f"wrote {MANIFEST_PATH}", flush=True)
    n_valid_neg = sum(entry["valid_in_negatives"] for entry in candidates["users"])
    print(f"users={len(candidates['users'])} valid_item_as_negative={n_valid_neg}", flush=True)

    rows = []
    for model, arch, num_queries in RUNS:
        run_dir = ML1M / arch
        best_path = run_dir / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError(best_path)
        parsed = load_args(run_dir, model, num_queries, max_item)
        parsed.batch_size = args.batch_size
        model_obj = model_for(parsed).to(parsed.device)
        state = torch.load(best_path, map_location="cpu")
        model_obj.load_state_dict(state)
        loader = DataLoader(
            StrictFinetuneDataset(parsed, raw_sequences, "test"),
            sampler=SequentialSampler(raw_sequences),
            batch_size=args.batch_size,
        )
        jsonl = run_dir / "test_sasrec_original_100neg_per_user.jsonl"
        metrics, _ = evaluate(
            model_obj,
            loader,
            raw_sequences,
            max_item,
            parsed.device,
            "sasrec_original_100neg",
            jsonl,
            candidates,
        )
        payload = {
            "protocol": "sasrec_original_100neg",
            "model": parsed.model_name,
            "architecture_id": arch,
            "checkpoint_path": str(best_path.resolve()),
            "candidate_manifest_path": str(MANIFEST_PATH.resolve()),
            "candidate_manifest_sha256": manifest_hash(candidates),
            "metrics": metrics,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "sasrec_original_100neg.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        rows.append(payload)
        print(
            f"{arch:28s} HIT@10={metrics['hit@10']:.4f} NDCG@10={metrics['ndcg@10']:.4f} "
            f"HIT@20={metrics['hit@20']:.4f}",
            flush=True,
        )
        del model_obj
    SUMMARY_PATH.write_text(
        json.dumps(
            {
                "protocol": "sasrec_original_100neg",
                "dataset": "ml-1m",
                "candidate_manifest_sha256": manifest_hash(candidates),
                "valid_item_as_negative": n_valid_neg,
                "runs": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
