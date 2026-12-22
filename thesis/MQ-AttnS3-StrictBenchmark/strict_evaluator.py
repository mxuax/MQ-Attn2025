"""Unified strict full-sort and fixed-candidate evaluator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def manifest_hash(manifest):
    """Hash protocol content, excluding the non-semantic build timestamp."""
    stable_manifest = dict(manifest)
    stable_manifest.pop("created_at", None)
    return hashlib.sha256(json.dumps(stable_manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_candidate_manifest(raw_sequences, max_item, seed, negative_count=99):
    rng = np.random.default_rng(seed)
    records = []
    for user_id, sequence in enumerate(raw_sequences):
        unseen = np.setdiff1d(np.arange(1, max_item + 1), np.array(sorted(set(sequence))), assume_unique=True)
        if len(unseen) < negative_count:
            raise ValueError(f"User {user_id} lacks {negative_count} unseen candidates.")
        records.append({"user_id": user_id, "positive": sequence[-1], "negatives": rng.choice(unseen, negative_count, replace=False).tolist()})
    return {"protocol": "strict_matched_v1_sampled_99neg", "seed": seed, "negative_count": negative_count, "users": records}


def candidate_weights(model, max_item):
    """Return embeddings for real IDs 1..max_item; dummy/mask/padding excluded."""
    return model.item_embeddings.weight[1 : max_item + 1]


def _rank(scores, target_index):
    target_score = scores[target_index]
    return int((scores > target_score).sum().item())


def _per_user_record(user_id, target, sequence, protocol, rank, target_score, ranking, observed_tail):
    rank = int(rank)
    return {
        "user_id": int(user_id),
        "target_item": int(target),
        "seq_length": len(sequence) - 1,
        "target_in_history": int(target in sequence[:-observed_tail]),
        "protocol": protocol,
        "rank": rank,
        "target_score": float(target_score),
        "top_items": ranking,
        "hit@1": int(rank < 1),
        "hit@5": int(rank < 5),
        "hit@10": int(rank < 10),
        "hit@20": int(rank < 20),
        "ndcg@1": float(1 / np.log2(rank + 2)) if rank < 1 else 0.0,
        "ndcg@5": float(1 / np.log2(rank + 2)) if rank < 5 else 0.0,
        "ndcg@10": float(1 / np.log2(rank + 2)) if rank < 10 else 0.0,
        "ndcg@20": float(1 / np.log2(rank + 2)) if rank < 20 else 0.0,
    }


def _aggregate_from_ranks(ranks):
    ranks = np.asarray(ranks, dtype=np.int64)
    return {
        "hit@1": float(np.mean(ranks < 1)),
        "hit@5": float(np.mean(ranks < 5)),
        "hit@10": float(np.mean(ranks < 10)),
        "hit@20": float(np.mean(ranks < 20)),
        "ndcg@1": float(np.mean(np.where(ranks < 1, 1.0 / np.log2(ranks + 2), 0.0))),
        "ndcg@5": float(np.mean(np.where(ranks < 5, 1.0 / np.log2(ranks + 2), 0.0))),
        "ndcg@10": float(np.mean(np.where(ranks < 10, 1.0 / np.log2(ranks + 2), 0.0))),
        "ndcg@20": float(np.mean(np.where(ranks < 20, 1.0 / np.log2(ranks + 2), 0.0))),
        "mrr": float(np.mean(1.0 / (ranks + 1))),
        "num_users": int(len(ranks)),
    }


def masked_history_indices(sequence, max_item, target, observed_tail=1):
    """0-based catalogue indices of previously observed items, excluding the target.

    Full-sort evaluation masks consumed history with ``-inf`` so that already
    seen IDs are not re-ranked. The held-out ground-truth target remains
    rankable even if it appeared earlier in the user history (repeat next-item).
    """
    history = sequence[:-observed_tail]
    indices = []
    seen = set()
    for item in history:
        if not (1 <= item <= max_item) or item == target or item in seen:
            continue
        indices.append(item - 1)
        seen.add(item)
    return indices


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    raw_sequences,
    max_item,
    device,
    protocol,
    output_jsonl,
    candidate_manifest=None,
    topk=20,
    observed_tail=1,
):
    """Evaluate model while preserving user-level rank, score, and ranked list.

    Pass ``output_jsonl=None`` to skip per-user dump and top-k materialisation.
    Training validation should use that path; final test dumps keep the jsonl.
    """
    model.eval()
    records = []
    ranks_acc = []
    dump = output_jsonl is not None
    candidate_by_user = None
    if candidate_manifest is not None:
        candidate_by_user = {entry["user_id"]: entry for entry in candidate_manifest["users"]}

    catalogue_ids = None
    if protocol == "full_sort":
        catalogue_ids = torch.arange(1, max_item + 1, device=device)

    for batch in dataloader:
        user_ids, input_ids, _, _, answers = (value.to(device) for value in batch[:5])
        user_ids = user_ids.view(-1)
        answers = answers.view(-1)
        representation = model.finetune(input_ids)[:, -1, :]
        full_scores = representation @ candidate_weights(model, max_item).T
        uid_list = [int(value) for value in user_ids.detach().cpu().tolist()]
        ans_list = [int(value) for value in answers.detach().cpu().tolist()]
        if protocol == "full_sort":
            scores = full_scores
            for offset, (user_id, target) in enumerate(zip(uid_list, ans_list)):
                mask_idx = masked_history_indices(raw_sequences[user_id], max_item, int(target), observed_tail)
                if mask_idx:
                    scores[offset, mask_idx] = -torch.inf
            target_index = answers.long() - 1
            target_scores = scores.gather(1, target_index.unsqueeze(1))
            ranks = (scores > target_scores).sum(dim=1)
            rank_list = ranks.detach().cpu().tolist()
            ranks_acc.extend(int(rank) for rank in rank_list)
            if dump:
                selected = min(topk, scores.size(1))
                top_idx = torch.topk(scores, selected).indices
                top_items = catalogue_ids[top_idx].detach().cpu().tolist()
                score_list = target_scores.squeeze(1).detach().cpu().tolist()
                for offset, user_id in enumerate(uid_list):
                    records.append(
                        _per_user_record(
                            user_id,
                            ans_list[offset],
                            raw_sequences[user_id],
                            protocol,
                            rank_list[offset],
                            score_list[offset],
                            top_items[offset],
                            observed_tail,
                        )
                    )
        elif protocol in ("sampled_99neg", "sasrec_original_100neg"):
            id_rows = []
            for offset, user_id in enumerate(uid_list):
                entry = candidate_by_user[user_id]
                target = int(ans_list[offset])
                if target != entry["positive"]:
                    raise ValueError(f"Candidate target mismatch for user {user_id}.")
                id_rows.append([target] + entry["negatives"])
            item_ids = torch.tensor(id_rows, device=device, dtype=torch.long)
            scores = torch.gather(full_scores, 1, item_ids - 1)
            target_scores = scores[:, :1]
            ranks = (scores > target_scores).sum(dim=1)
            rank_list = ranks.detach().cpu().tolist()
            ranks_acc.extend(int(rank) for rank in rank_list)
            if dump:
                selected = min(topk, scores.size(1))
                top_idx = torch.topk(scores, selected).indices
                top_items = item_ids.gather(1, top_idx).detach().cpu().tolist()
                score_list = target_scores.squeeze(1).detach().cpu().tolist()
                for offset, user_id in enumerate(uid_list):
                    records.append(
                        _per_user_record(
                            user_id,
                            ans_list[offset],
                            raw_sequences[user_id],
                            protocol,
                            rank_list[offset],
                            score_list[offset],
                            top_items[offset],
                            observed_tail,
                        )
                    )
        else:
            raise ValueError(f"Unsupported protocol: {protocol}")

    if dump:
        Path(output_jsonl).parent.mkdir(parents=True, exist_ok=True)
        with Path(output_jsonl).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        aggregate = {
            key: float(np.mean([record[key] for record in records]))
            for key in ("hit@1", "hit@5", "hit@10", "hit@20", "ndcg@1", "ndcg@5", "ndcg@10", "ndcg@20")
        }
        aggregate["mrr"] = float(np.mean([1 / (record["rank"] + 1) for record in records]))
        aggregate["num_users"] = len(records)
        return aggregate, records
    return _aggregate_from_ranks(ranks_acc), records
