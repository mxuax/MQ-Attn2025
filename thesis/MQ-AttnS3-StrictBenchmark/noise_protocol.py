"""Shared LastFM-aligned history-perturbation scoring.

Imported by both S3 and SAS evaluators so neither script has to import the
other family's ``models`` module.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strict_evaluator import candidate_weights, masked_history_indices

PERTURBATIONS = (
    "last_item_deletion",
    "last_item_replacement_random",
    "random_item_insertion",
    "middle_item_deletion",
)
METRICS = ("hit@1", "hit@5", "hit@10", "hit@20", "ndcg@5", "ndcg@10", "ndcg@20", "mrr")


class TestHistoryDataset(Dataset):
    def __init__(self, sequences, max_length, user_ids=None):
        self.sequences, self.max_length = sequences, max_length
        self.user_ids = user_ids

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        user_id = self.user_ids[index] if self.user_ids is not None else index
        sequence = self.sequences[index]
        padded = ([0] * (self.max_length - len(sequence)) + sequence)[-self.max_length :]
        return torch.tensor(user_id, dtype=torch.long), torch.tensor(padded, dtype=torch.long)


def random_unseen(rng, excluded, max_item):
    while True:
        item = int(rng.integers(1, max_item + 1))
        if item not in excluded:
            return item


def perturb_history(history, target, max_item, perturbation, seed, user_id, insertion_position):
    """Return a deterministic perturbation of an unpadded history and metadata."""
    values = list(history)
    rng = np.random.default_rng(np.random.SeedSequence([seed, user_id, PERTURBATIONS.index(perturbation)]))
    metadata = {"applied": True}
    if perturbation == "last_item_deletion":
        values.pop()
    elif perturbation == "last_item_replacement_random":
        replacement = random_unseen(rng, set(values) | {target}, max_item)
        metadata["replacement_item"] = replacement
        values[-1] = replacement
    elif perturbation == "random_item_insertion":
        inserted = random_unseen(rng, set(values) | {target}, max_item)
        position = len(values) - 1 if insertion_position == "recent" else int(rng.integers(0, len(values) + 1))
        metadata.update({"inserted_item": inserted, "insertion_index": position})
        values.insert(position, inserted)
    elif perturbation == "middle_item_deletion":
        position = len(values) // 2
        metadata["deleted_index"] = position
        values.pop(position)
    else:
        raise ValueError(f"Unsupported perturbation: {perturbation}")
    if not values:
        raise ValueError(f"Perturbation {perturbation} produced an empty history for user {user_id}.")
    return values, metadata


def perturb_offset(history, target, max_item, kind, offset, seed, user_id):
    """Delete or replace the item ``offset`` positions from the terminal.

    ``offset=1`` is the last history item. Replacement keeps positions;
    deletion left-shifts the prefix and is reported separately.
    """
    values = list(history)
    index = len(values) - offset
    if index < 0 or (kind == "deletion" and len(values) <= 1):
        return None, {"applied": False, "reason": "history_shorter_than_offset", "offset": offset}
    rng = np.random.default_rng(np.random.SeedSequence([seed, user_id, offset, 0 if kind == "deletion" else 1]))
    metadata = {"applied": True, "kind": kind, "offset": offset, "original_item": values[index]}
    if kind == "deletion":
        values.pop(index)
    elif kind == "replacement":
        replacement = random_unseen(rng, set(values) | {target}, max_item)
        metadata["replacement_item"] = replacement
        values[index] = replacement
    else:
        raise ValueError(f"Unsupported recency kind: {kind}")
    if not values:
        return None, {"applied": False, "reason": "empty_history", "offset": offset}
    return values, metadata


def rbo_at_k(original, perturbed, persistence=0.9):
    overlap, weighted = set(), 0.0
    for depth, (left, right) in enumerate(zip(original, perturbed), start=1):
        overlap.update((left, right))
        shared = len(set(original[:depth]).intersection(perturbed[:depth]))
        weighted += (1 - persistence) * (persistence ** (depth - 1)) * shared / depth
    shared_at_k = len(set(original).intersection(perturbed)) / len(original)
    return weighted + (persistence ** len(original)) * shared_at_k


def make_record(user_id, target, protocol, scores, item_ids, target_index, topk=20):
    rank = int((scores > scores[target_index]).sum().item())
    ranking = item_ids[torch.topk(scores, min(topk, scores.numel())).indices].tolist()
    record = {"user_id": user_id, "target_item": target, "protocol": protocol, "rank": rank, "top_items": ranking}
    for cutoff in (1, 5, 10, 20):
        record[f"hit@{cutoff}"] = int(rank < cutoff)
        record[f"ndcg@{cutoff}"] = float(1 / np.log2(rank + 2)) if rank < cutoff else 0.0
    record["mrr"] = float(1 / (rank + 1))
    return record


@torch.no_grad()
def evaluate_pair(
    model,
    base_histories,
    perturbed_histories,
    raw_sequences,
    max_item,
    device,
    protocol,
    candidates,
    batch_size,
    excluded_noise_items=None,
    user_ids=None,
):
    loader = DataLoader(
        TestHistoryDataset(base_histories, max_length=50, user_ids=user_ids),
        batch_size=batch_size,
    )
    perturbed_loader = DataLoader(
        TestHistoryDataset(perturbed_histories, max_length=50, user_ids=user_ids),
        batch_size=batch_size,
    )
    candidate_by_user = {entry["user_id"]: entry for entry in candidates["users"]} if candidates else None
    weights, records = candidate_weights(model, max_item), []
    model.eval()
    for (user_ids, base_inputs), (_, perturbed_inputs) in zip(loader, perturbed_loader):
        user_ids, base_inputs, perturbed_inputs = user_ids.to(device), base_inputs.to(device), perturbed_inputs.to(device)
        base_scores_all = model.finetune(base_inputs)[:, -1, :] @ weights.T
        perturbed_scores_all = model.finetune(perturbed_inputs)[:, -1, :] @ weights.T
        for offset, user_id in enumerate(user_ids.tolist()):
            target = raw_sequences[user_id][-1]
            if protocol == "full_sort":
                item_ids = torch.arange(1, max_item + 1, device=device)
                base_scores, perturbed_scores = base_scores_all[offset].clone(), perturbed_scores_all[offset].clone()
                observed = masked_history_indices(raw_sequences[user_id], max_item, target, observed_tail=1)
                if observed:
                    mask = torch.tensor(observed, device=device)
                    base_scores[mask] = -torch.inf
                    perturbed_scores[mask] = -torch.inf
                if excluded_noise_items and user_id in excluded_noise_items:
                    noise_index = excluded_noise_items[user_id] - 1
                    base_scores[noise_index] = -torch.inf
                    perturbed_scores[noise_index] = -torch.inf
                target_index = target - 1
            else:
                entry = candidate_by_user[user_id]
                if target != entry["positive"]:
                    raise ValueError(f"Candidate target mismatch for user {user_id}.")
                item_ids = [target] + entry["negatives"]
                if excluded_noise_items and user_id in excluded_noise_items:
                    item_ids = [item for item in item_ids if item != excluded_noise_items[user_id]]
                item_ids = torch.tensor(item_ids, device=device)
                base_scores, perturbed_scores = base_scores_all[offset][item_ids - 1], perturbed_scores_all[offset][item_ids - 1]
                target_index = 0
            base = make_record(user_id, target, protocol, base_scores, item_ids, target_index)
            perturbed = make_record(user_id, target, protocol, perturbed_scores, item_ids, target_index)
            consistency = {}
            for cutoff in (1, 5, 10, 20):
                left, right = base["top_items"][:cutoff], perturbed["top_items"][:cutoff]
                intersection = len(set(left).intersection(right))
                consistency[f"jaccard@{cutoff}"] = intersection / len(set(left).union(right))
                consistency[f"intersection@{cutoff}"] = intersection / cutoff
                consistency[f"rbo@{cutoff}"] = rbo_at_k(left, right)
            consistency["pca@1"] = int(base["top_items"][0] == perturbed["top_items"][0])
            records.append({"user_id": user_id, "base": base, "perturbed": perturbed, "consistency": consistency})
    return records


def aggregate(records):
    result = {"num_users": len(records)}
    for scope in ("base", "perturbed"):
        result[f"{scope}_accuracy"] = {
            metric: float(np.mean([record[scope][metric] for record in records])) for metric in METRICS
        }
    keys = records[0]["consistency"].keys()
    result["consistency"] = {key: float(np.mean([record["consistency"][key] for record in records])) for key in keys}
    return result
