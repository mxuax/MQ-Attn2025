"""Re-score existing checkpoints with the corrected full-sort mask (CPU only).

Writes sidecar ``test_full_sort_per_user.keep_target.jsonl`` and
``results_keep_target.json`` so original artefacts are not overwritten.
Does not use the GPU: Sports Long-15 pretraining must not be interrupted.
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
LEGACY, WINDOWED, SAS, TPGCR = (
    WORKSPACE / "MQ-AttnS3",
    WORKSPACE / "MQ-AttnS3-WindowedMIQ",
    WORKSPACE / "MQ-AttnSAS-StrictBenchmark",
    WORKSPACE / "MQ-AttnS3-TPGCR",
)
sys.path[:0] = [str(LEGACY), str(WINDOWED), str(TPGCR), str(ROOT)]

from strict_data import StrictFinetuneDataset, load_strict_splits
from strict_evaluator import evaluate
from utils import get_item2attribute_json, set_seed


def resolve(path_value, run_dir: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute() and path.exists():
        return path
    for candidate in (WORKSPACE / path, run_dir / path, ROOT / path):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(path_value)


def load_s3_model(config, max_item, attributes, attribute_size, device):
    from models import S3RecModel
    from miq_models import WindowedMIQS3RecModel

    args = argparse.Namespace(**{k: v for k, v in config.items() if k != "device"})
    args.max_item, args.item_size, args.mask_id = max_item, max_item + 2, max_item + 1
    args.item2attribute, args.attribute_size = attributes, attribute_size + 1
    args.device = device
    args.cuda_condition = False
    model_id = config.get("model") or config.get("architecture_id", "q1")
    if model_id in {"q1", "last_fm"} or str(config.get("architecture_id", "")).startswith("q1"):
        model = S3RecModel(args)
    else:
        model = WindowedMIQS3RecModel(args)
    return model, args


def load_sas_model(config, max_item, device):
    if str(SAS) not in sys.path:
        sys.path.insert(0, str(SAS))
    sys.modules.pop("models", None)
    from models import model_for

    args = argparse.Namespace(**{k: v for k, v in config.items() if k not in {"device", "item2attribute"}})
    args.max_item = max_item
    args.item_size = max_item + 2
    args.attribute_size = 1
    args.item2attribute = {}
    args.device = device
    args.cuda_condition = False
    return model_for(args), args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("s3", "sas"), required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = torch.device("cpu")
    run_dir = args.run_dir
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    set_seed(int(config.get("seed", 42)))

    data_name = config["data_name"]
    if args.family == "s3":
        data_file = resolve(config["data_file"], run_dir)
        attr_path = data_file.with_name(f"{data_name}_item2attributes.json")
        attributes, attribute_size = get_item2attribute_json(str(attr_path))
    else:
        data_file = resolve(Path(config["data_dir"]) / f"{data_name}.txt", run_dir)
        attributes, attribute_size = {}, 0

    _, raw, _, max_item = load_strict_splits(data_file)
    if args.family == "s3":
        model, model_args = load_s3_model(config, max_item, attributes, attribute_size, device)
    else:
        model, model_args = load_sas_model(config, max_item, device)
    model_args.max_seq_length = int(config.get("max_seq_length", 50))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.to(device).eval()

    loader = DataLoader(
        StrictFinetuneDataset(model_args, raw, "test"),
        sampler=SequentialSampler(raw),
        batch_size=args.batch_size,
    )
    jsonl = run_dir / "test_full_sort_per_user.keep_target.jsonl"
    metrics, records = evaluate(model, loader, raw, max_item, device, "full_sort", jsonl)
    repeat_n = sum(r["target_in_history"] for r in records)
    payload = {
        "protocol": "strict_matched_v1_keep_target_full_sort",
        "run_dir": str(run_dir.resolve()),
        "n_users": metrics["num_users"],
        "n_test_target_in_history": repeat_n,
        "full_sort": metrics,
        "previous_full_sort": json.loads((run_dir / "results.json").read_text(encoding="utf-8")).get("full_sort")
        if (run_dir / "results.json").exists()
        else None,
    }
    (run_dir / "results_keep_target.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
