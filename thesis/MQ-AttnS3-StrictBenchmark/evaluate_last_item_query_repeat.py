"""Score a trained Windowed MIQ checkpoint with last-item-repeated queries.

This is an inference-only, parameter-matched control: the same weights and
query-aggregation depth, but every query slot copies the current item instead
of reading earlier window items. CPU by default so the Sports pretrain is
not interrupted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
LEGACY, WINDOWED = WORKSPACE / "MQ-AttnS3", WORKSPACE / "MQ-AttnS3-WindowedMIQ"
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(ROOT)]

from miq_models import WindowedMIQS3RecModel
from strict_data import StrictFinetuneDataset, load_strict_splits
from strict_evaluator import evaluate
from utils import get_item2attribute_json, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = torch.device("cpu")
    run_dir = args.run_dir
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    set_seed(int(config.get("seed", 42)))

    data_file = Path(config["data_file"])
    if not data_file.is_absolute():
        data_file = WORKSPACE / data_file
    data_name = config["data_name"]
    attributes, attribute_size = get_item2attribute_json(str(data_file.with_name(f"{data_name}_item2attributes.json")))
    _, raw, _, max_item = load_strict_splits(data_file)

    ns = argparse.Namespace(**{k: v for k, v in config.items() if k != "device"})
    ns.max_item, ns.item_size, ns.mask_id = max_item, max_item + 2, max_item + 1
    ns.item2attribute, ns.attribute_size = attributes, attribute_size + 1
    ns.query_construction = "repeat_current"
    model = WindowedMIQS3RecModel(ns)
    model.query_construction = "repeat_current"
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.to(device).eval()

    loader = DataLoader(
        StrictFinetuneDataset(ns, raw, "test"),
        sampler=SequentialSampler(raw),
        batch_size=args.batch_size,
    )
    jsonl = run_dir / "test_full_sort_per_user.last_item_queries.jsonl"
    metrics, _ = evaluate(model, loader, raw, max_item, device, "full_sort", jsonl)
    previous = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["full_sort"]
    payload = {
        "control": "last_item_query_repeat_inference",
        "run_dir": str(run_dir.resolve()),
        "windowed_full_sort": previous,
        "last_item_query_full_sort": metrics,
        "delta_hit@10": metrics["hit@10"] - previous["hit@10"],
        "delta_ndcg@10": metrics["ndcg@10"] - previous["ndcg@10"],
    }
    (run_dir / "results_last_item_queries.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
